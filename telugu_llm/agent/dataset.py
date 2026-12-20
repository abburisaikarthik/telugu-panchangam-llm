"""Generate tool-use conversations for fine-tuning (Stage 4).

    python -m telugu_llm.agent.dataset            # -> data/sft/{train,val}.jsonl

Each example is one conversation: a question in Telugu, English or Tenglish,
the tool call the model should make, the real engine result, and an answer
written from that result in the question's language:

    user:        repu vizag lo rahukalam eppudu?
    tool_call:   {"date":"tomorrow","city":"visakhapatnam","fields":["rahu_kalam"]}
    tool_result: {... "rahu_kalam":["07:52 AM - 09:15 AM"]}
    assistant:   repu (21 Dec 2026, Monday) Visakhapatnam lo rahukalam 07:52 AM - 09:15 AM.

Answers are written by code from the tool result, so every time in them is
correct by construction: the model learns to copy, not to invent.

Validation has two parts:
  * "seen" phrasings with new dates and cities;
  * "unseen" phrasings: 1 in 5 question templates is never used for
    training, to test whether the model generalises beyond the templates.
"""

from __future__ import annotations

import json
import random
import re
from datetime import date, timedelta
from multiprocessing import Pool
from pathlib import Path

from telugu_llm.data.romanize import Romanizer

from .chat_format import dumps, system_prompt
from .tool import run

OUT_DIR = Path("data/sft")

# ---------------------------------------------------------------- vocabulary

ITEMS = {  # field: (question names te / en / tl, answer name te / en / tl)
    "rahu_kalam": (["రాహుకాలం", "రాహు కాలం"], ["Rahu Kalam", "Rahu Kaal", "rahukalam", "Rahukaal"],
                   ["rahukalam", "rahu kalam", "raahukaalam", "rahu kaalam", "rahukaalam"],
                   ("రాహుకాలం", "Rahu Kalam", "rahukalam")),
    "yamagandam": (["యమగండం", "యమగండ కాలం"], ["Yamagandam", "Yamaganda", "Yamaganda Kalam"],
                   ["yamagandam", "yamaganda kalam", "yamaganda kaalam"],
                   ("యమగండం", "Yamagandam", "yamagandam")),
    "gulika_kalam": (["గుళిక కాలం", "గుళికకాలం"], ["Gulika Kalam", "Gulika Kaal", "Gulikai Kalam"],
                     ["gulika kalam", "gulikakalam", "gulika kaalam"],
                     ("గుళిక కాలం", "Gulika Kalam", "gulika kalam")),
    "durmuhurtham": (["దుర్ముహూర్తం"], ["Durmuhurtham", "Durmuhurtam", "Dur Muhurtham"],
                     ["durmuhurtham", "durmuhurtam", "dur muhurtham"],
                     ("దుర్ముహూర్తం", "Durmuhurtham", "durmuhurtham")),
    "varjyam": (["వర్జ్యం"], ["Varjyam", "Varjyam time"], ["varjyam", "varjyam time", "varjam"],
                ("వర్జ్యం", "Varjyam", "varjyam")),
    "amrita_kalam": (["అమృత ఘడియలు", "అమృత కాలం", "అమృతకాలం"],
                     ["Amrita Kalam", "Amrit Kaal", "Amrutha Kalam"],
                     ["amrutha ghadiyalu", "amrita kalam", "amrutha kalam", "amruta gadiyalu"],
                     ("అమృత ఘడియలు", "Amrita Kalam", "amrutha ghadiyalu")),
    "abhijit_muhurtham": (["అభిజిత్ ముహూర్తం"],
                          ["Abhijit Muhurtham", "Abhijit Muhurat", "Abhijit Muhurta"],
                          ["abhijit muhurtham", "abhijit muhurtam", "abhijith muhurtham"],
                          ("అభిజిత్ ముహూర్తం", "Abhijit Muhurtham", "abhijit muhurtham")),
    "brahma_muhurtham": (["బ్రహ్మ ముహూర్తం"], ["Brahma Muhurtham", "Brahma Muhurta", "Brahma Muhurat"],
                         ["brahma muhurtham", "brahma muhurtam", "bramha muhurtham"],
                         ("బ్రహ్మ ముహూర్తం", "Brahma Muhurtham", "brahma muhurtham")),
    "sunrise": (["సూర్యోదయం"], ["sunrise"], ["suryodayam", "sunrise", "sooryodayam"],
                ("సూర్యోదయం", "sunrise", "suryodayam")),
    "sunset": (["సూర్యాస్తమయం"], ["sunset"], ["suryastamayam", "sunset"],
               ("సూర్యాస్తమయం", "sunset", "suryastamayam")),
    "tithi": (["తిథి", "తిధి"], ["tithi", "thithi"], ["tithi", "thithi", "tidhi", "thidhi"],
              ("తిథి", "tithi", "tithi")),
    "nakshatra": (["నక్షత్రం"], ["nakshatra", "nakshatram", "star (nakshatra)"],
                  ["nakshatram", "nakshathram", "nakshatra", "nakshtram"],
                  ("నక్షత్రం", "nakshatra", "nakshatram")),
    "yoga": (["యోగం"], ["yoga", "yogam"], ["yogam", "yoga"], ("యోగం", "yoga", "yogam")),
    "karana": (["కరణం"], ["karana", "karanam"], ["karanam", "karana"], ("కరణం", "karana", "karanam")),
    "masa": (["మాసం", "తెలుగు నెల"], ["Telugu month", "masa", "lunar month"],
             ["masam", "telugu nela", "maasam"], ("మాసం", "Telugu month", "masam")),
    "paksha": (["పక్షం"], ["paksha", "paksham"], ["paksham", "paksha"], ("పక్షం", "paksha", "paksham")),
    "samvatsara": (["సంవత్సరం పేరు", "తెలుగు సంవత్సరం"], ["Telugu year name", "samvatsara", "Telugu year"],
                   ["samvatsaram peru", "telugu samvatsaram", "samvatsaram"],
                   ("సంవత్సరం", "Telugu year", "samvatsaram")),
}
LANG_IDX = {"te": 0, "en": 1, "tl": 2}
TIME = ["rahu_kalam", "yamagandam", "gulika_kalam", "durmuhurtham", "varjyam", "amrita_kalam",
        "abhijit_muhurtham", "brahma_muhurtham"]
CLOCK = ["sunrise", "sunset"]
SPANS = ["tithi", "nakshatra", "yoga", "karana"]
NAMES = ["masa", "paksha", "samvatsara"]

WHEN = {  # relative date: question words te / en / tl, answer word te / en / tl
    "today": (["ఈరోజు", "ఈ రోజు", "నేడు"], ["today"],
              ["ee roju", "eeroju", "ivala", "ivvala", "today", "nedu"], ("ఈరోజు", "Today", "ee roju")),
    "tomorrow": (["రేపు"], ["tomorrow"], ["repu", "reepu", "tomorrow"], ("రేపు", "Tomorrow", "repu")),
    "day_after_tomorrow": (["ఎల్లుండి"], ["the day after tomorrow", "day after tomorrow"],
                           ["ellundi"], ("ఎల్లుండి", "The day after tomorrow", "ellundi")),
    "yesterday": (["నిన్న"], ["yesterday"], ["ninna", "yesterday"], ("నిన్న", "Yesterday", "ninna")),
}
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]
MONTHS_TE = ["జనవరి", "ఫిబ్రవరి", "మార్చి", "ఏప్రిల్", "మే", "జూన్", "జూలై", "ఆగస్టు",
             "సెప్టెంబర్", "అక్టోబర్", "నవంబర్", "డిసెంబర్"]

CITIES = {  # key: names te / en / tl
    "hyderabad": (["హైదరాబాద్", "హైదరాబాదు"], ["Hyderabad"], ["hyderabad", "hyd"]),
    "vijayawada": (["విజయవాడ", "బెజవాడ"], ["Vijayawada", "Bezawada"], ["vijayawada", "bezawada"]),
    "visakhapatnam": (["విశాఖపట్నం", "విశాఖ", "వైజాగ్"], ["Visakhapatnam", "Vizag"],
                      ["vizag", "vishakapatnam", "visakhapatnam", "vishaka"]),
    "tirupati": (["తిరుపతి"], ["Tirupati", "Tirupathi"], ["tirupati", "tirupathi"]),
    "warangal": (["వరంగల్"], ["Warangal"], ["warangal"]),
    "guntur": (["గుంటూరు"], ["Guntur"], ["guntur", "gunturu"]),
    "nellore": (["నెల్లూరు"], ["Nellore"], ["nellore", "nelluru"]),
    "kurnool": (["కర్నూలు"], ["Kurnool"], ["kurnool", "karnulu"]),
    "rajahmundry": (["రాజమహేంద్రవరం", "రాజమండ్రి"], ["Rajahmundry", "Rajamahendravaram"],
                    ["rajahmundry", "rajamandri", "rajamahendravaram"]),
    "kakinada": (["కాకినాడ"], ["Kakinada"], ["kakinada"]),
    "karimnagar": (["కరీంనగర్"], ["Karimnagar"], ["karimnagar"]),
    "khammam": (["ఖమ్మం"], ["Khammam"], ["khammam"]),
    "anantapur": (["అనంతపురం", "అనంతపూర్"], ["Anantapur", "Anantapuram"], ["anantapur", "anantapuram"]),
    "chennai": (["చెన్నై", "మద్రాసు"], ["Chennai", "Madras"], ["chennai", "madras"]),
    "bengaluru": (["బెంగళూరు"], ["Bengaluru", "Bangalore"], ["bangalore", "bengaluru"]),
}
UNKNOWN_CITIES = {"mumbai": ("ముంబై", "Mumbai", "mumbai"), "delhi": ("ఢిల్లీ", "Delhi", "delhi"),
                  "pune": ("పుణె", "Pune", "pune"), "kolkata": ("కోల్‌కతా", "Kolkata", "kolkata"),
                  "nizamabad": ("నిజామాబాద్", "Nizamabad", "nizamabad"),
                  "london": ("లండన్", "London", "london")}

# ---------------------------------------------------------------- templates
# {w} when (with "on"/"న"), {b} bare date, {c} city phrase, {i}/{j} item names.

Q = {
    "te": {
        "time": ["{w} {c} {i} ఎప్పుడు?", "{w} {c} {i} సమయం ఎంత?", "{c} {w} {i} ఎన్ని గంటలకు?",
                 "{w} {c} {i} ఎప్పటి నుండి ఎప్పటి వరకు?", "{i} {w} {c} ఎప్పుడు ఉంది?",
                 "{w} {c} {i} టైమింగ్స్ చెప్పండి", "{w} {c} {i} సమయం తెలియజేయండి",
                 "{c} {w} {i} ఏ సమయంలో?", "{w} {c} {i} ఎప్పుడండీ?", "{w} {i} ఎప్పుడు వస్తుంది {c}?"],
        "clock": ["{w} {c} {i} ఎప్పుడు?", "{w} {c} {i} సమయం ఎంత?", "{c} {w} {i} ఎన్ని గంటలకు?",
                  "{w} {c} {i} ఏ సమయంలో?", "{w} {i} టైమ్ చెప్పండి {c}"],
        "name": ["{w} {c} {i} ఏమిటి?", "{w} ఏ {i}?", "{w} {c} {i} ఏది?", "{i} {w} ఏంటి?",
                 "{w} {i} ఏమిటో చెప్పండి", "{w} {c} {i} ఏమిటి అండి?", "{w} ఏ {i} ఉంది?"],
        "vara": ["{b} ఏ వారం?", "{b} ఏ రోజు?", "{b} ఏ వారం అవుతుంది?", "{b} వారం ఏమిటి?", "{b} ఏ వారం వస్తుంది?"],
        "summary": ["{w} {c} పంచాంగం చెప్పండి", "{w} పంచాంగం ఏమిటి?", "{c} {w} పంచాంగం",
                    "{w} {c} పూర్తి పంచాంగం కావాలి", "{w} పంచాంగ వివరాలు చెప్పండి",
                    "{w} {c} పంచాంగం ఎలా ఉంది?"],
        "good_times": ["{w} {c} మంచి సమయం ఎప్పుడు?", "{w} శుభ సమయాలు ఏమిటి?",
                       "{w} {c} మంచి ముహూర్తాలు చెప్పండి", "{c} {w} శుభ ఘడియలు ఏవి?",
                       "{w} ఏ సమయం మంచిది {c}?"],
        "bad_times": ["{w} {c} చెడు సమయాలు ఏమిటి?", "{w} వర్జించవలసిన సమయాలు చెప్పండి",
                      "{w} {c} ఏ సమయాలు మంచివి కావు?", "{c} {w} అశుభ సమయాలు ఏవి?",
                      "{w} ఏ సమయంలో పనులు మొదలుపెట్టకూడదు {c}?"],
        "multi_time": ["{w} {c} {i} మరియు {j} ఎప్పుడు?", "{w} {i}, {j} సమయాలు చెప్పండి {c}",
                       "{c} {w} {i}, {j} ఎప్పుడెప్పుడు?"],
        "multi_name": ["{w} {c} {i} మరియు {j} ఏమిటి?", "{w} {i}, {j} చెప్పండి", "{w} {i} ఇంకా {j} ఏవి?"],
    },
    "en": {
        "time": ["When is {i} {w}{c}?", "What is the {i} timing {w}{c}?", "What time is {i} {w}{c}?",
                 "{i} {w}{c}?", "Tell me the {i} {w}{c}.", "{i} timings {w}{c} please",
                 "At what time is {i}{c} {w}?", "Could you tell me when {i} is {w}{c}?",
                 "What are the {i} hours {w}{c}?", "I want to know the {i} {w}{c}."],
        "clock": ["When is {i} {w}{c}?", "What time is {i} {w}{c}?", "{i} time {w}{c}?",
                  "Tell me the {i} time {w}{c}.", "At what time is {i} {w}{c}?"],
        "name": ["What is the {i} {w}{c}?", "Which {i} is it {w}?", "{i} {w}?",
                 "Tell me the {i} {w}{c}.", "What {i} is it {w}{c}?", "Can you tell me the {i} {w}?",
                 "Which {i} do we have {w}{c}?"],
        "vara": ["What day of the week is {b}?", "Which weekday is {b}?", "What day is {b}?",
                 "{b} is which day?", "Which day of the week falls on {b}?"],
        "summary": ["Give me the panchangam {w}{c}.", "What is the panchangam {w}{c}?", "Panchangam {w}{c}",
                    "Show the full panchangam {w}{c}.", "I need the Telugu panchangam {w}{c}.",
                    "Panchangam details {w}{c} please"],
        "good_times": ["What are the good times {w}{c}?", "When is an auspicious time {w}{c}?",
                       "Any shubh muhurat {w}{c}?", "Which times are good {w}{c}?",
                       "List the auspicious timings {w}{c}."],
        "bad_times": ["What are the bad times {w}{c}?", "Which times should I avoid {w}{c}?",
                      "When should I not start anything {w}{c}?", "List the inauspicious timings {w}{c}.",
                      "What times are inauspicious {w}{c}?"],
        "multi_time": ["When are {i} and {j} {w}{c}?", "{i} and {j} timings {w}{c}?",
                       "Tell me {i} and {j} {w}{c}."],
        "multi_name": ["What are the {i} and {j} {w}{c}?", "{i} and {j} {w}?",
                       "Tell me the {i} and {j} {w}{c}."],
    },
    "tl": {
        "time": ["{w} {c} {i} eppudu?", "{w} {c} {i} time entha?", "{w} {i} timings cheppandi {c}",
                 "{c} {w} {i} enni gantalaki?", "{i} {w} eppudu?", "{w} {c} {i} time enti?",
                 "{w} {i} eppati nundi eppati varaku?", "{w} {c} {i} ennintiki?",
                 "{i} timing {w} {c} cheppu", "{w} {c} {i} eppudu andi?"],
        "clock": ["{w} {c} {i} eppudu?", "{w} {c} {i} time entha?", "{w} {i} enni gantalaki?",
                  "{c} {w} {i} time cheppandi", "{w} {i} ennintiki {c}?"],
        "name": ["{w} {c} {i} enti?", "{w} e {i}?", "{w} {i} entandi?", "{i} {w} emiti?",
                 "{w} {c} {i} cheppandi", "{w} {i} edi?", "{w} {i} entho cheppu"],
        "vara": ["{b} e varam?", "{b} e roju?", "{b} ye vaaram vastundi?", "{b} vaaram enti?",
                 "{b} e day?"],
        "summary": ["{w} {c} panchangam cheppandi", "{w} panchangam enti?", "{c} {w} panchangam",
                    "{w} full panchangam kaavali {c}", "{w} panchangam details cheppu",
                    "{w} {c} panchangam ela undi?"],
        "good_times": ["{w} {c} manchi samayam eppudu?", "{w} subha samayalu enti?",
                       "{w} {c} manchi time cheppandi", "{w} e time manchidi?",
                       "{c} {w} manchi muhurtham timings"],
        "bad_times": ["{w} {c} chedu samayalu enti?", "{w} varjinchavalasina samayalu cheppandi",
                      "{w} {c} e time manchidi kaadu?", "{w} bad timings enti {c}?",
                      "{c} {w} ashubha samayalu"],
        "multi_time": ["{w} {c} {i} mariyu {j} eppudu?", "{w} {i}, {j} timings cheppandi {c}",
                       "{c} {w} {i} inka {j} eppudu?"],
        "multi_name": ["{w} {c} {i}, {j} enti?", "{w} {i} inka {j} cheppandi", "{w} {i} mariyu {j} emiti?"],
    },
}

CHAT = {  # no tool needed: (questions, answer)
    "te": [
        (["నమస్కారం", "హలో", "నమస్తే", "హాయ్"],
         "నమస్కారం! నేను తెలుగు పంచాంగం సహాయకుడిని. తిథి, నక్షత్రం, రాహుకాలం, శుభ సమయాలు అడగండి."),
        (["ధన్యవాదాలు", "థాంక్స్", "చాలా థాంక్స్"], "మీకు స్వాగతం! ఇంకేమైనా పంచాంగం వివరాలు కావాలంటే అడగండి."),
        (["నువ్వు ఎవరు?", "మీరు ఏమి చేయగలరు?", "నువ్వు ఏం చేస్తావు?"],
         "నేను తెలుగు పంచాంగం సహాయకుడిని. ఏ తేదీకైనా, మీ నగరానికి తిథి, నక్షత్రం, రాహుకాలం, మంచి సమయాలు చెప్పగలను."),
        (["భారత ప్రధాని ఎవరు?", "ఈరోజు వాతావరణం ఎలా ఉంది?", "ఒక కథ చెప్పు", "క్రికెట్ స్కోర్ ఎంత?",
          "బంగారం ధర ఎంత?"], "క్షమించండి, నేను పంచాంగం ప్రశ్నలకు మాత్రమే సమాధానం ఇవ్వగలను."),
    ],
    "en": [
        (["Hello", "Hi", "Namaste", "Good morning"],
         "Hello! I am a Telugu Panchangam assistant. Ask me about tithi, nakshatra, Rahu Kalam or good times."),
        (["Thanks", "Thank you", "Thanks a lot"], "You're welcome! Ask me anything else about the Panchangam."),
        (["Who are you?", "What can you do?", "How can you help me?"],
         "I am a Telugu Panchangam assistant. For any date and city I can tell you the tithi, "
         "nakshatra, Rahu Kalam and good times."),
        (["Who is the Prime Minister of India?", "What is the weather today?", "Tell me a joke",
          "What is the cricket score?", "What is the gold price today?"],
         "Sorry, I can only answer Panchangam questions."),
    ],
    "tl": [
        (["namaskaram", "hello", "hi andi", "namaste"],
         "namaskaram! nenu Telugu panchangam assistant ni. tithi, nakshatram, rahukalam, manchi samayalu adagandi."),
        (["thanks", "dhanyavadalu", "thank you andi"], "welcome andi! inka emaina panchangam details kaavalante adagandi."),
        (["nuvvu evaru?", "meeru emi cheyagalaru?", "nuvvu em chestavu?"],
         "nenu Telugu panchangam assistant ni. e date kaina, mee city ki tithi, nakshatram, rahukalam, "
         "manchi samayalu cheppagalanu."),
        (["india PM evaru?", "ee roju weather ela undi?", "oka katha cheppu", "cricket score entha?",
          "bangaram dhara entha?"], "sorry andi, nenu panchangam prashnalaki matrame samadhanam ivvagalanu."),
    ],
}


# ---------------------------------------------------------------- helpers

def te_lo(name: str) -> str:
    """Telugu locative: హైదరాబాద్ -> హైదరాబాద్‌లో (ZWNJ after a final virama)."""
    return name + ("\u200cలో" if name.endswith("\u0c4d") else "లో")


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([?.,])", r"\1", s)


def explicit_date(rng: random.Random, today: date, lang: str) -> tuple[str, str, str]:
    """A spelled-out date: (tool-call value, {w} form, {b} form)."""
    with_year = rng.random() < 0.3
    if with_year:
        d = date(rng.randint(2015, 2040), rng.randint(1, 12), rng.randint(1, 28))
    else:
        d = date(today.year, 1, 1) + timedelta(days=rng.randrange(365))
    m_en, m_te = MONTHS_EN[d.month - 1], MONTHS_TE[d.month - 1]
    if lang == "te":
        forms = ([f"{d.day} {m_te} {d.year}", f"{d.day}-{d.month}-{d.year}", f"{d.day}/{d.month}/{d.year}"]
                 if with_year else [f"{d.day} {m_te}", f"{m_te} {d.day}"])
        b = rng.choice(forms)
        return d.isoformat(), b + (" న" if b[-1].isdigit() else "న"), b
    if lang == "en":
        forms = ([f"{d.day} {m_en} {d.year}", f"{m_en} {d.day}, {d.year}", f"{d.day}/{d.month}/{d.year}"]
                 if with_year else [f"{d.day} {m_en}", f"{m_en} {d.day}", f"{ordinal(d.day)} {m_en}",
                                    f"{m_en[:3]} {d.day}"])
        b = rng.choice(forms)
        return d.isoformat(), "on " + b, b
    forms = ([f"{d.day} {m_en.lower()} {d.year}", f"{d.day}/{d.month}/{d.year}"]
             if with_year else [f"{d.day} {m_en.lower()}", f"{m_en.lower()} {d.day}", f"{m_en[:3].lower()} {d.day}"])
    b = rng.choice(forms)
    return d.isoformat(), b + rng.choice([" na", " roju", ""]), b


class Answers:
    """Writes the answer text from a tool result."""

    def __init__(self, lang: str, res: dict, when: str | None) -> None:
        self.lang, self.r = lang, res
        k = LANG_IDX[lang]
        aw = WHEN[when][3][k] if when else None
        dt = res["date_text"]
        day = res["day_te"] if lang == "te" else res["day"]
        if lang == "en":
            self.prefix = f"{aw}, {dt} ({day})" if aw else f"On {dt} ({day})"
        else:
            self.prefix = f"{aw} ({dt}, {day})" if aw else f"{dt} ({day})"
        self.city = {"te": te_lo(res["city_te"]), "en": res["city"], "tl": res["city"] + " lo"}[lang]
        self.join = {"te": " మరియు ", "en": " and ", "tl": " mariyu "}[lang]

    def name(self, field):
        return ITEMS[field][3][LANG_IDX[self.lang]]

    def time(self, field):
        L, n, p, c = self.r[field], self.name(field), self.prefix, self.city
        if self.lang == "te":
            if not L:
                why = " బుధవారం అభిజిత్ ముహూర్తం ఉండదు." if field == "abhijit_muhurtham" else ""
                return f"{p} {c} {n} {'లేవు' if field == 'amrita_kalam' else 'లేదు'}.{why}"
            return f"{p} {c} {n} {self.join.join(L)}."
        if self.lang == "en":
            if not L:
                why = " Abhijit Muhurtham is not observed on Wednesdays." if field == "abhijit_muhurtham" else ""
                return f"{p}, there is no {n} in {c}.{why}"
            return f"{p}, {n} in {c} is {self.join.join(L)}."
        if not L:
            why = " budhavaram abhijit muhurtham undadu." if field == "abhijit_muhurtham" else ""
            return f"{p} {c} {n} ledu.{why}"
        return f"{p} {c} {n} {self.join.join(L)}."

    def clock(self, field):
        t, n, p, c = self.r[field], self.name(field), self.prefix, self.city
        return {"te": f"{p} {c} {n} {t}.", "en": f"{p}, {n} in {c} is at {t}.",
                "tl": f"{p} {c} {n} {t}."}[self.lang]

    def spans(self, field):
        S, n, p, c = self.r[field], self.name(field), self.prefix, self.city
        if self.lang == "te":
            return f"{p} {c} {n}: " + ", తర్వాత ".join(f"{s['te']} {s['until']} వరకు" for s in S) + "."
        if self.lang == "en":
            return f"{p}, the {n} in {c} is " + ", then ".join(f"{s['en']} until {s['until']}" for s in S) + "."
        return f"{p} {c} {n}: " + ", taruvata ".join(f"{s['en']} {s['until']} varaku" for s in S) + "."

    def simple(self, field):
        v, n, p = self.r[field], self.name(field), self.prefix
        return {"te": f"{p} {n}: {v['te']}.", "en": f"{p}, the {n} is {v['en']}.",
                "tl": f"{p} {n}: {v['en']}."}[self.lang]

    def vara(self, when):
        r = self.r
        aw = WHEN[when][3][LANG_IDX[self.lang]] if when else None
        if self.lang == "te":
            return f"{aw} ({r['date_text']}) {r['day_te']}." if aw else f"{r['date_text']} {r['day_te']}."
        if self.lang == "en":
            return f"{aw} ({r['date_text']}) is {r['day']}." if aw else f"{r['date_text']} is a {r['day']}."
        return f"{aw} ({r['date_text']}) {r['day']}." if aw else f"{r['date_text']} {r['day']}."

    def times_list(self, field):
        G, p, c = self.r[field], self.prefix, self.city
        good = field == "good_times"
        if self.lang == "te":
            head = f"{p} {c} {'శుభ సమయాలు' if good else 'వర్జించవలసిన సమయాలు'}:"
            return head + "".join(f"\n- {g['te']}: {g['time']}" for g in G)
        if self.lang == "en":
            head = f"{p}, {'auspicious times' if good else 'times to avoid'} in {c}:"
            return head + "".join(f"\n- {g['en']}: {g['time']}" for g in G)
        head = f"{p} {c} {'manchi samayalu' if good else 'varjinchavalasina samayalu'}:"
        return head + "".join(f"\n- {g['en']}: {g['time']}" for g in G)

    def summary(self):
        r, p = self.r, self.prefix
        t, k = r["tithi"], r["nakshatra"]
        if self.lang == "te":
            nxt = lambda S: f"{S[0]['te']} {S[0]['until']} వరకు" + (f", తర్వాత {S[1]['te']}" if len(S) > 1 else "")
            return (f"{p} {r['city_te']} పంచాంగం:\n"
                    f"సంవత్సరం: {r['samvatsara']['te']}, మాసం: {r['masa']['te']}, {r['paksha']['te']}\n"
                    f"తిథి: {nxt(t)}\nనక్షత్రం: {nxt(k)}\n"
                    f"సూర్యోదయం: {r['sunrise']}, సూర్యాస్తమయం: {r['sunset']}\n"
                    f"రాహుకాలం: {self.join.join(r['rahu_kalam'])}")
        if self.lang == "en":
            nxt = lambda S: f"{S[0]['en']} until {S[0]['until']}" + (f", then {S[1]['en']}" if len(S) > 1 else "")
            return (f"{p}, panchangam for {r['city']}:\n"
                    f"Year: {r['samvatsara']['en']}, month: {r['masa']['en']}, {r['paksha']['en']}\n"
                    f"Tithi: {nxt(t)}\nNakshatra: {nxt(k)}\n"
                    f"Sunrise: {r['sunrise']}, sunset: {r['sunset']}\n"
                    f"Rahu Kalam: {self.join.join(r['rahu_kalam'])}")
        nxt = lambda S: f"{S[0]['en']} {S[0]['until']} varaku" + (f", taruvata {S[1]['en']}" if len(S) > 1 else "")
        return (f"{p} {r['city']} panchangam:\n"
                f"samvatsaram: {r['samvatsara']['en']}, masam: {r['masa']['en']}, {r['paksha']['en']}\n"
                f"tithi: {nxt(t)}\nnakshatram: {nxt(k)}\n"
                f"suryodayam: {r['sunrise']}, suryastamayam: {r['sunset']}\n"
                f"rahukalam: {self.join.join(r['rahu_kalam'])}")

    def field(self, f, when):
        if f in TIME:
            return self.time(f)
        if f in CLOCK:
            return self.clock(f)
        if f in SPANS:
            return self.spans(f)
        if f in NAMES:
            return self.simple(f)
        if f == "vara":
            return self.vara(when)
        if f in ("good_times", "bad_times"):
            return self.times_list(f)
        return self.summary()


def unknown_city_answer(lang: str, names: tuple[str, str, str]) -> str:
    known_en = ", ".join(CITIES[k][1][0] for k in CITIES)
    if lang == "te":
        known_te = ", ".join(CITIES[k][0][0] for k in CITIES)
        return f"క్షమించండి, {names[0]} కోసం నా దగ్గర పంచాంగం లేదు. ఈ నగరాలకు చెప్పగలను: {known_te}."
    if lang == "en":
        return f"Sorry, I don't have Panchangam data for {names[1]}. I can answer for: {known_en}."
    return f"sorry andi, {names[2]} ki naa daggara panchangam ledu. ee cities ki cheppagalanu: {known_en}."


# ---------------------------------------------------------------- one example

KIND_WEIGHTS = [("time", 40), ("clock", 6), ("name", 18), ("vara", 4), ("summary", 9),
                ("good_times", 4), ("bad_times", 4), ("multi_time", 4), ("multi_name", 3),
                ("unknown_city", 3), ("chat", 5)]
LANG_WEIGHTS = [("te", 40), ("tl", 35), ("en", 25)]
WHEN_WEIGHTS = [("today", 33), ("tomorrow", 24), ("day_after_tomorrow", 7), ("yesterday", 6),
                ("explicit", 25), ("omitted", 5)]


def wpick(rng, pairs):
    return rng.choices([a for a, _ in pairs], weights=[w for _, w in pairs])[0]


def pick_template(rng, lang, kind, split, need_city=False):
    """1 in 5 templates (index % 5 == 4) is held out for the "unseen" split."""
    ts = [t for i, t in enumerate(Q[lang][kind]) if (i % 5 == 4) == (split == "unseen")]
    with_city = [t for t in ts if "{c}" in t]
    return rng.choice(with_city if need_city and with_city else ts)


def make_example(rng: random.Random, split: str, romanize: Romanizer) -> dict:
    lang = wpick(rng, LANG_WEIGHTS)
    k = LANG_IDX[lang]
    kind = wpick(rng, KIND_WEIGHTS)
    # Only kinds with 5+ templates have a held-out one; chit-chat has none.
    while split == "unseen" and kind in ("multi_time", "multi_name", "chat"):
        kind = wpick(rng, KIND_WEIGHTS)
    today = date(2018, 1, 1) + timedelta(days=rng.randrange(365 * 18))
    msgs = [{"role": "system", "content": system_prompt(today)}]

    if kind == "chat":
        qs, a = rng.choice(CHAT[lang])
        msgs += [{"role": "user", "content": rng.choice(qs)}, {"role": "assistant", "content": a}]
        return {"lang": lang, "kind": kind, "split": split, "today": today.isoformat(), "messages": msgs}

    # Romanized-Telugu questions give Tenglish more natural variety.
    qlang = "te" if (lang == "tl" and rng.random() < 0.3) else lang
    qk = LANG_IDX[qlang]

    # when
    w_kind = wpick(rng, WHEN_WEIGHTS)
    if kind == "vara" and w_kind in ("omitted", "today") and rng.random() < 0.7:
        w_kind = "explicit"
    if w_kind == "explicit":
        call_date, w, b = explicit_date(rng, today, qlang)
        when = None
    else:
        when = "today" if w_kind == "omitted" else w_kind
        call_date = when
        w = "" if w_kind == "omitted" else rng.choice(WHEN[when][qk])
        b = w or rng.choice(WHEN["today"][qk])

    # template, then city: a template without a {c} slot means the default city
    unknown = None
    if kind == "unknown_city":
        # The question must name the city, so only kinds with a {c} template
        # in this split (some held-out sets have none).
        held = split == "unseen"
        kind_t = rng.choice([k for k in ("time", "name", "summary")
                             if any("{c}" in t for i, t in enumerate(Q[qlang][k]) if (i % 5 == 4) == held)])
    else:
        kind_t = kind
    tmpl = pick_template(rng, qlang, kind_t, split, need_city=kind == "unknown_city")
    if kind == "unknown_city":
        unknown = rng.choice(sorted(UNKNOWN_CITIES))
        city_key, cname = unknown, UNKNOWN_CITIES[unknown][qk]
    else:
        if "{c}" not in tmpl or rng.random() < 0.45:
            city_key, cname = "hyderabad", None
        else:
            city_key = rng.choice(sorted(CITIES))
            cname = rng.choice(CITIES[city_key][qk])
    if cname is None:
        c = ""
    else:
        c = {"te": te_lo(cname), "en": rng.choice([" in ", " for ", " at "]) + cname,
             "tl": cname + rng.choice([" lo", " lo", ""])}[qlang]

    # fields
    if kind_t == "time":
        fields = [rng.choice(TIME)]
    elif kind_t == "clock":
        fields = [rng.choice(CLOCK)]
    elif kind_t == "name":
        fields = [rng.choice(SPANS + SPANS + NAMES)]
    elif kind_t == "multi_time":
        fields = rng.sample(TIME, 2)
    elif kind_t == "multi_name":
        fields = rng.sample(SPANS, 2)
    elif kind_t in ("vara", "summary", "good_times", "bad_times"):
        fields = [kind_t]
    names = [rng.choice(ITEMS[f][qk]) for f in fields if f in ITEMS]

    q = tidy(tmpl.format(w=w, b=b, c=c, i=names[0] if names else "", j=names[1] if len(names) > 1 else ""))
    if qlang == "en" and rng.random() < 0.25:
        q = q.lower()
    if qlang != lang:       # Telugu question -> romanized Tenglish
        q = romanize(q)

    call = {"date": call_date, "city": city_key, "fields": fields}
    res = run(call, today)
    if unknown:
        answer = unknown_city_answer(lang, UNKNOWN_CITIES[unknown])
    else:
        A = Answers(lang, res, when)
        answer = "\n".join(A.field(f, when) for f in fields)
    msgs += [{"role": "user", "content": q},
             {"role": "tool_call", "content": dumps(call)},
             {"role": "tool_result", "content": dumps(res)},
             {"role": "assistant", "content": answer}]
    return {"lang": lang, "kind": kind, "split": split, "today": today.isoformat(), "messages": msgs}


def _chunk(args):
    seed, n, split = args
    rng = random.Random(seed)
    romanize = Romanizer(seed=seed)
    return [make_example(rng, split, romanize) for _ in range(n)]


def build(n_train: int = 40_000, n_val_seen: int = 500, n_val_unseen: int = 500,
          workers: int = 8) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {"train": [(1000 + i, 1000, "seen") for i in range(n_train // 1000)],
            "val": [(900_001, n_val_seen, "seen"), (900_002, n_val_unseen, "unseen")]}
    counts = {}
    with Pool(workers) as pool:
        for name, chunks in jobs.items():
            rows = [ex for part in pool.map(_chunk, chunks) for ex in part]
            with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for ex in rows:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            counts[name] = len(rows)
    return counts


if __name__ == "__main__":
    import time
    t = time.time()
    print(build(), f"{time.time() - t:.0f}s")
