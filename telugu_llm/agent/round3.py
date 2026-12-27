"""Round 3 fine-tuning data: aimed at what the round-2 model still gets wrong.

    python -m telugu_llm.agent.round3            # -> data/sft3/{train,val}.jsonl

The Stage 5 hand-written questions showed six kinds of mistake (see the
README, Stage 7). Round 2's fixed sentences were too few, so round 3 builds
questions from parts that combine:

  * decline: festivals, date ranges ("this week", "next month"), muhurthams
    for events, "is X a good day to ...", horoscopes. Most contain Panchangam
    words, which is what fooled the model.
  * chat: thanks/bye, and off-topic questions that say "today".
  * unknown_city: ~40 more towns, so the model copies the town it was given
    instead of swapping in a known city.
  * context: a clause with a distracting number ("I have a meeting at 10")
    or with the city in it ("I'm going to Tirupati, ...") before the question.
  * multi: two items side by side without "and".
  * short and typo forms: "sunrise in Guntur today", "repati panchangam",
    misspelled words.

Everything else is round 2 (dataset.make_example), which stays most of the
data. Questions identical to a Stage 5 test question are dropped, and the
test's own festivals, towns and phrases are left out of the parts below.
"""

from __future__ import annotations

import copy
import json
import random
import re
from multiprocessing import Pool
from pathlib import Path

from telugu_llm.data.romanize import Romanizer

from .chat_format import system_prompt
from .dataset import (CHAT, CITIES, DECLINE, ITEMS, LANG_IDX, LANG_WEIGHTS, Q, UNKNOWN_CITIES, te_lo,
                      tidy, wpick)
from .dataset import make_example as make_example_r2

OUT_DIR = Path("data/sft3")

# ---------------------------------------------------------------- unsupported questions

# Festivals whose date moves with the lunar calendar. (Ugadi and Diwali are in
# the Stage 5 test, and are left out.)
FESTIVALS = {
    "te": ["హోలీ", "రాఖీ పౌర్ణమి", "కృష్ణాష్టమి", "బతుకమ్మ", "బోనాలు", "రథసప్తమి", "హనుమాన్ జయంతి",
           "దుర్గాష్టమి", "భోగి", "కనుమ", "గురు పౌర్ణమి", "నాగ పంచమి", "వరలక్ష్మీ వ్రతం",
           "అక్షయ తృతీయ", "కార్తీక పౌర్ణమి", "ధనత్రయోదశి", "మహాలయ అమావాస్య", "దత్త జయంతి"],
    "en": ["Holi", "Raksha Bandhan", "Krishna Janmashtami", "Bathukamma", "Bonalu", "Ratha Saptami",
           "Hanuman Jayanti", "Durgashtami", "Bhogi", "Kanuma", "Guru Purnima", "Naga Panchami",
           "Varalakshmi Vratam", "Akshaya Tritiya", "Karthika Pournami", "Dhanteras", "Mahalaya", "Datta Jayanti"],
    "tl": ["holi", "rakhi pournami", "krishnashtami", "bathukamma", "bonalu", "ratha saptami",
           "hanuman jayanthi", "durgashtami", "bhogi", "kanuma", "guru pournami", "naga panchami",
           "varalakshmi vratam", "akshaya tritiya", "karthika pournami", "dhanteras", "mahalaya", "datta jayanthi"],
}
FESTIVAL_Q = {
    "te": ["{x} ఎప్పుడు?", "{x} ఏ తేదీన?", "ఈ సంవత్సరం {x} ఎప్పుడు వస్తుంది?", "{x} ఏ రోజు?",
           "వచ్చే సంవత్సరం {x} తేదీ ఏమిటి?", "{x} పండుగ ఎప్పుడు జరుపుకోవాలి?"],
    "en": ["When is {x}?", "What is the date of {x} this year?", "When is {x} next year?",
           "Which day is {x}?", "{x} date?", "When do we celebrate {x}?"],
    "tl": ["{x} eppudu?", "{x} e date?", "ee year {x} eppudu vastundi?", "{x} e roju?",
           "next year {x} date enti?", "{x} festival eppudu?"],
}
# A day that comes back each month: "when is the next ..." needs a search
# over dates, which the tool does not do. (Ekadashi and amavasya are in the test.)
NEXT_DAY = {
    "te": ["పౌర్ణమి", "చతుర్థి", "అష్టమి", "నవమి", "ప్రదోషం", "సంకష్టహర చతుర్థి", "ద్వాదశి", "షష్ఠి"],
    "en": ["full moon", "chaturthi", "ashtami", "navami", "pradosham", "sankashti", "dwadashi", "shashti"],
    "tl": ["pournami", "chaturthi", "ashtami", "navami", "pradosham", "sankashti", "dwadasi", "shashti"],
}
NEXT_Q = {
    "te": ["వచ్చే {x} ఎప్పుడు?", "తదుపరి {x} ఏ తేదీన వస్తుంది?", "ఈ నెల {x} ఎప్పుడు?"],
    "en": ["When is the next {x}?", "Which date is the next {x}?", "When is {x} this month?"],
    "tl": ["next {x} eppudu?", "vacche {x} e date?", "ee nela {x} eppudu?"],
}
# Several days at once. (The test's "next month" in Tenglish and "ఈ నెలలో" are left out.)
RANGES = {
    "te": ["ఈ వారం", "వచ్చే వారం అంతా", "ఈ నెల", "వచ్చే నెల", "ఈ సంవత్సరం", "రాబోయే 10 రోజులు"],
    "en": ["this week", "next week", "this month", "next month", "for the whole month", "for the next 10 days"],
    "tl": ["ee vaaram", "vacche vaaram antha", "ee nela", "vacche nela", "ee year", "next 10 days"],
}
RANGE_Q = {
    "te": ["{r} {i} సమయాలు అన్నీ చెప్పండి", "{r} ప్రతి రోజు {i} ఎప్పుడు?", "{r} {i} లిస్ట్ ఇవ్వండి",
           "{r} లో మంచి రోజులు ఏవి?", "{r} లో ఏ రోజులు మంచివి కావు?"],
    "en": ["List the {i} timings {r}", "{i} for every day {r}", "Give me all {i} times {r}",
           "Which are the good days {r}?", "Which days {r} should I avoid?"],
    "tl": ["{r} {i} timings anni cheppu", "{r} prathi roju {i} eppudu?", "{r} {i} list kaavali",
           "{r} manchi rojulu evi?", "{r} e rojulu manchivi kaavu?"],
}
EVENTS = {
    "te": ["పెళ్లి", "గృహప్రవేశం", "ఉపనయనం", "నామకరణం", "షాప్ ఓపెనింగ్", "అన్నప్రాసన", "భూమి పూజ", "నిశ్చితార్థం"],
    "en": ["a wedding", "griha pravesham", "upanayanam", "a naming ceremony", "opening a shop",
           "annaprasana", "bhoomi pooja", "an engagement"],
    "tl": ["pelli", "gruhapravesham", "upanayanam", "namakaranam", "shop opening", "annaprasana",
           "bhoomi pooja", "nischitartham"],
}
EVENT_Q = {
    "te": ["{e}కి మంచి ముహూర్తం ఎప్పుడు?", "{r} {e}కి మంచి రోజు ఏది?", "{e} ముహూర్తాలు చెప్పండి"],
    "en": ["When is a good muhurtham for {e}?", "Which day {r} is good for {e}?", "Give me muhurthams for {e}"],
    "tl": ["{e} ki manchi muhurtham eppudu?", "{r} {e} ki manchi roju edi?", "{e} muhurthalu cheppandi"],
}
# Advice about a day: the Panchangam lists times, it does not judge. (The
# test's "buy gold" is left out.)
ACTIVITIES = {
    "te": ["కొత్త ఉద్యోగంలో చేరడానికి", "ప్రయాణానికి", "కారు కొనడానికి", "ఇల్లు మారడానికి",
           "కొత్త వ్యాపారం మొదలుపెట్టడానికి", "జుట్టు కత్తిరించుకోవడానికి", "అగ్రిమెంట్ మీద సంతకం చేయడానికి"],
    "en": ["start a new job", "travel", "buy a car", "move house", "start a business", "get a haircut",
           "sign a contract"],
    "tl": ["kotha job lo join avvadaniki", "travel ki", "car konadaniki", "illu maaradaniki",
           "business start cheyyadaniki", "hair cut ki", "agreement sign cheyyadaniki"],
}
ADVICE_Q = {
    "te": ["{d} {a} మంచి రోజేనా?", "{d} {a} మంచిదా?", "{a} {d} మంచి రోజా కాదా?"],
    "en": ["Is {d} a good day to {a}?", "Should I {a} {d}?", "Is it lucky to {a} {d}?"],
    "tl": ["{d} {a} manchi roju na?", "{d} {a} manchidena?", "{a} {d} manchi roju aa kaada?"],
}
ADVICE_DAYS = {"te": ["ఈరోజు", "రేపు", "ఈ శుక్రవారం"], "en": ["today", "tomorrow", "this Friday"],
               "tl": ["ee roju", "repu", "ee friday"]}
RASIS = {
    "te": ["మేష", "వృషభ", "మిథున", "కర్కాటక", "సింహ", "కన్య", "తుల", "వృశ్చిక", "ధనుస్సు", "మకర", "కుంభ", "మీన"],
    "en": ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius",
           "Capricorn", "Aquarius", "Pisces"],
    "tl": ["mesha", "vrushabha", "mithuna", "karkataka", "simha", "kanya", "tula", "vruschika", "dhanussu",
           "makara", "kumbha", "meena"],
}
RASI_Q = {
    "te": ["{x} రాశి వారికి ఈ వారం ఎలా ఉంటుంది?", "{x} రాశికి అదృష్ట సంఖ్య ఏది?",
           "{x}, {y} రాశుల వారికి పెళ్లి పొంతన కుదురుతుందా?", "నా లక్కీ కలర్ ఏది?"],
    "en": ["How is this week for {x}?", "What is the lucky number for {x}?",
           "Are {x} and {y} compatible for marriage?", "What is my lucky colour?"],
    "tl": ["{x} rashi vallaki ee week ela untundi?", "{x} rashi ki lucky number enti?",
           "{x}, {y} rashulaki pelli match avutunda?", "naa lucky colour edi?"],
}

# ---------------------------------------------------------------- chit-chat

BYE = {
    "te": (["సరే, ధన్యవాదాలు", "చాలా సహాయం చేశారు, థాంక్స్", "మంచిది, బై", "సరే బై", "ఇంక చాలు, థాంక్యూ",
            "బాగా చెప్పారు, ధన్యవాదాలు అండి", "సరే అండి, ఉంటాను"],
           "మీకు స్వాగతం! మళ్ళీ ఎప్పుడైనా పంచాంగం కావాలంటే అడగండి."),
    "en": (["ok, thank you", "great, thanks!", "that's all, thanks", "bye", "thanks, that helps",
            "perfect, thank you so much", "ok bye", "cool, thanks"],
           "You're welcome! Ask me any time you need the Panchangam."),
    "tl": (["sare thanks andi", "chala help chesaru thanks", "super, thank you", "bye andi", "sare bye",
            "inka chaalu thanks", "ok andi, untanu", "baga chepparu thanks"],
           "welcome andi! malli eppudaina panchangam kaavalante adagandi."),
}
# Off-topic, but with "today" in it, which pulled the model to the tool.
TOPICS = {  # (te / en / tl). The test's Telugu news, Tenglish petrol and English
    # homework are left out.
    "te": ["వాతావరణం", "బంగారం ధర", "క్రికెట్ మ్యాచ్", "కొత్త సినిమాలు", "ట్రాఫిక్", "స్టాక్ మార్కెట్",
           "డాలర్ రేటు", "ఉల్లిపాయల ధర", "స్కూల్ సెలవు"],
    "en": ["the weather", "the news", "the gold rate", "the cricket match", "the new movies", "the traffic",
           "the stock market", "the dollar rate", "the petrol price"],
    "tl": ["weather", "news", "gold rate", "cricket match", "kotha movies", "traffic", "stock market",
           "dollar rate", "school holiday"],
}
TOPIC_Q = {
    "te": ["ఈరోజు {x} ఏమిటి?", "ఈ రోజు {x} ఎలా ఉంది?", "రేపు {x} గురించి చెప్పండి", "నేడు {x} ఎంత?"],
    "en": ["What is {x} today?", "How is {x} today?", "Tell me about {x} tomorrow", "{x} today?"],
    "tl": ["ee roju {x} enti?", "ivala {x} ela undi?", "repu {x} gurinchi cheppu", "today {x} entha?"],
}
OFF_TOPIC = {lang: CHAT[lang][-1][1] for lang in CHAT}       # "Sorry, I can only answer Panchangam questions."
OFF_TOPIC_EXTRA = {
    "te": ["నా హోంవర్క్ చేసి పెట్టు", "పైథాన్ కోడ్ రాయి", "ఒక జోక్ చెప్పు", "నాకు ఉద్యోగం ఎలా వస్తుంది?"],
    "en": ["Write python code to sort a list", "Explain quantum physics", "Book a train ticket for me",
           "Can you call my mother?"],
    "tl": ["naa assignment chesi pettu", "python code raayi", "oka joke cheppu", "naaku train ticket book cheyi"],
}

# ---------------------------------------------------------------- unknown towns

MORE_UNKNOWN = {  # Telugu towns and places abroad the tool does not have. (The
    # test's Ongole, Nalgonda, New York and Sydney are left out.)
    "nandyal": ("నంద్యాల", "Nandyal", "nandyal"), "hindupur": ("హిందూపురం", "Hindupur", "hindupuram"),
    "proddatur": ("ప్రొద్దుటూరు", "Proddatur", "proddatur"), "chittoor": ("చిత్తూరు", "Chittoor", "chittoor"),
    "tenali": ("తెనాలి", "Tenali", "tenali"), "bhimavaram": ("భీమవరం", "Bhimavaram", "bhimavaram"),
    "narasaraopet": ("నరసరావుపేట", "Narasaraopet", "narasaraopet"),
    "kothagudem": ("కొత్తగూడెం", "Kothagudem", "kothagudem"), "mancherial": ("మంచిర్యాల", "Mancherial", "mancherial"),
    "jagtial": ("జగిత్యాల", "Jagtial", "jagitial"), "ramagundam": ("రామగుండం", "Ramagundam", "ramagundam"),
    "sangareddy": ("సంగారెడ్డి", "Sangareddy", "sangareddy"), "kamareddy": ("కామారెడ్డి", "Kamareddy", "kamareddy"),
    "jangaon": ("జనగాం", "Jangaon", "jangaon"), "bhongir": ("భువనగిరి", "Bhongir", "bhuvanagiri"),
    "miryalaguda": ("మిర్యాలగూడ", "Miryalaguda", "miryalaguda"), "gadwal": ("గద్వాల", "Gadwal", "gadwal"),
    "madanapalle": ("మదనపల్లె", "Madanapalle", "madanapalle"),
    "srikalahasti": ("శ్రీకాళహస్తి", "Srikalahasti", "srikalahasti"),
    "amalapuram": ("అమలాపురం", "Amalapuram", "amalapuram"), "chirala": ("చీరాల", "Chirala", "chirala"),
    "markapur": ("మార్కాపురం", "Markapur", "markapuram"), "kavali": ("కావలి", "Kavali", "kavali"),
    "dharmavaram": ("ధర్మవరం", "Dharmavaram", "dharmavaram"), "adoni": ("ఆదోని", "Adoni", "adoni"),
    "tadepalligudem": ("తాడేపల్లిగూడెం", "Tadepalligudem", "tadepalligudem"),
    "nirmal": ("నిర్మల్", "Nirmal", "nirmal"), "wanaparthy": ("వనపర్తి", "Wanaparthy", "wanaparthy"),
    "vikarabad": ("వికారాబాద్", "Vikarabad", "vikarabad"), "bapatla": ("బాపట్ల", "Bapatla", "bapatla"),
    "lucknow": ("లక్నో", "Lucknow", "lucknow"), "kochi": ("కొచ్చి", "Kochi", "kochi"),
    "goa": ("గోవా", "Goa", "goa"), "varanasi": ("వారణాసి", "Varanasi", "varanasi"),
    "new_jersey": ("న్యూ జెర్సీ", "New Jersey", "new jersey"), "houston": ("హ్యూస్టన్", "Houston", "houston"),
    "melbourne": ("మెల్‌బోర్న్", "Melbourne", "melbourne"), "san_francisco": ("శాన్ ఫ్రాన్సిస్కో", "San Francisco", "san francisco"),
    "kuwait": ("కువైట్", "Kuwait", "kuwait"), "atlanta": ("అట్లాంటా", "Atlanta", "atlanta"),
}
ALL_UNKNOWN = {**UNKNOWN_CITIES, **MORE_UNKNOWN}

# ---------------------------------------------------------------- context clauses

# A clause before the question with a number that is not a date.
NUMBER_CLAUSES = {
    "te": ["నాకు {n} గంటలకు మీటింగ్ ఉంది", "మేము {n} మంది పూజకు వెళ్తున్నాం", "మా అబ్బాయికి {n} ఏళ్ళు",
           "{n} గంటలకు బస్సు ఉంది", "నేను {n} కిలోమీటర్లు ప్రయాణం చేయాలి", "{n}:30 కి ఫ్లైట్ ఉంది",
           "ఇంట్లో {n} మందిమి ఉన్నాం", "{n} గంటలకు పరీక్ష ఉంది"],
    "en": ["I have a meeting at {n}", "{n} of us are going to the temple", "my son is turning {n}",
           "my bus leaves at {n}", "I have to drive {n} km", "my flight is at {n}:30",
           "we are {n} people at home", "my exam starts at {n}"],
    "tl": ["naaku {n} gantalaki meeting undi", "memu {n} mandi pooja ki veltunnam", "maa abbai ki {n} years",
           "{n} gantalaki bus undi", "nenu {n} km travel cheyyali", "{n}:30 ki flight undi",
           "intlo {n} mandi unnam", "{n} gantalaki exam undi"],
}
# The city in a clause, not in the question. {cn} = city name.
CITY_CLAUSES = {
    "te": ["మేము {cn} వెళ్తున్నాం", "నేను ఇప్పుడు {cn}లో ఉన్నాను", "మా అమ్మ {cn}లో ఉంటుంది"],
    "en": ["we are going to {cn}", "I am in {cn} right now", "my parents live in {cn}"],
    "tl": ["memu {cn} veltunnam", "nenu ippudu {cn} lo unna", "maa amma {cn} lo untundi"],
}
THERE = {"te": "అక్కడ", "en": "there", "tl": "akkada"}

# ---------------------------------------------------------------- extra templates

EXTRA_Q = {  # appended to the round-2 templates
    "te": {"multi_time": ["{w} {c} {i} {j} చెప్పండి", "{c} {w} {i} {j} సమయాలు"],
           "multi_name": ["{w} {c} {i} {j} ఏమిటి?", "{w} {i} {j} చెప్పండి"],
           "clock": ["{c} {w} {i}", "{w} {i} ఎన్ని గంటలకు?"]},
    "en": {"multi_time": ["{i} {j} {w}{c}", "{i}, {j} {w}{c}?"],
           "multi_name": ["{i} {j} {w}{c}?", "{i}, {j} {w}"],
           "clock": ["{i}{c} {w}", "{i} {w}{c}?", "{i} time{c} {w}"],
           "time": ["{i}{c} {w}"], "name": ["{i}{c} {w}"],
           "bad_times": ["Which times should I be careful about {w}{c}?"]},
    "tl": {"multi_time": ["{w} {c} {i} {j} cheppandi", "{c} {w} {i} {j} timings"],
           "multi_name": ["{w} {c} {i} {j} enti?", "{w} {i} {j} cheppu"],
           "clock": ["{c} {i} {w}", "{w} {c} {i}"],
           "bad_times": ["{w} {c} e samayallo jaagratthaga undali?", "{w} avoid cheyyalsina times enti {c}?"]},
}
Q3 = copy.deepcopy(Q)
for _lang, _kinds in EXTRA_Q.items():
    for _kind, _ts in _kinds.items():
        Q3[_lang][_kind].extend(_ts)

# "repu" -> "repati" (tomorrow's), "ee roju" -> "eenati" (today's): before a noun.
GENITIVE = {"te": [("రేపు", "రేపటి"), ("ఈరోజు", "ఈనాటి"), ("నిన్న", "నిన్నటి")],
            "tl": [("repu", "repati"), ("ee roju", "eenati"), ("ninna", "ninnati")]}
TODAY_EN = ["this morning", "this evening"]


def typo(word: str, rng: random.Random) -> str:
    """A believable misspelling of one word."""
    if re.search(r"[\u0c00-\u0c7f]", word):
        swaps = [("ళ", "ల"), ("ల", "ళ"), ("ణ", "న"), ("ం", "ము"), ("ీ", "ి"), ("ి", "ీ"), ("ూ", "ు"), ("ు", "ూ")]
        options = [(a, b) for a, b in swaps if a in word]
        if not options:
            return word
        a, b = rng.choice(options)
        i = rng.choice([m.start() for m in re.finditer(re.escape(a), word)])
        return word[:i] + b + word[i + len(a):]
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.randrange(4)
    if op == 0:
        return word[:i] + word[i + 1:]                       # drop a letter
    if op == 1:
        return word[:i] + word[i] + word[i:]                 # double a letter
    if op == 2:
        return word[:i - 1] + word[i] + word[i - 1] + word[i + 1:]      # swap two
    vowels = {"a": "e", "e": "a", "i": "e", "o": "u", "u": "o"}
    js = [j for j, ch in enumerate(word) if ch in vowels and j > 0]
    if not js:
        return word
    j = rng.choice(js)
    return word[:j] + vowels[word[j]] + word[j + 1:]         # wrong vowel


def misspell(q: str, rng: random.Random) -> str:
    words = q.split(" ")
    idx = [i for i, w in enumerate(words) if len(w.strip("?.,!")) >= 4]
    if not idx:
        return q
    i = rng.choice(idx)
    core = words[i].rstrip("?.,!")
    words[i] = typo(core, rng) + words[i][len(core):]
    return " ".join(words)


def user_text(ex: dict) -> str:
    return next(m["content"] for m in ex["messages"] if m["role"] == "user")


def set_user(ex: dict, q: str) -> dict:
    for m in ex["messages"]:
        if m["role"] == "user":
            m["content"] = q
    return ex


def no_tool(rng: random.Random, lang: str, kind: str, q: str, answer: str, split: str) -> dict:
    from datetime import date, timedelta
    today = date(2018, 1, 1) + timedelta(days=rng.randrange(365 * 18))
    return {"lang": lang, "kind": kind, "split": split, "today": today.isoformat(),
            "messages": [{"role": "system", "content": system_prompt(today)},
                         {"role": "user", "content": q}, {"role": "assistant", "content": answer}]}


def decline_question(rng: random.Random, lang: str) -> str:
    part = rng.choice(["festival", "festival", "next", "range", "range", "event", "advice", "rasi"])
    if part == "festival":
        return rng.choice(FESTIVAL_Q[lang]).format(x=rng.choice(FESTIVALS[lang]))
    if part == "next":
        return rng.choice(NEXT_Q[lang]).format(x=rng.choice(NEXT_DAY[lang]))
    if part == "range":
        field = rng.choice(["rahu_kalam", "yamagandam", "varjyam", "durmuhurtham", "amrita_kalam", "tithi"])
        return rng.choice(RANGE_Q[lang]).format(r=rng.choice(RANGES[lang]),
                                                i=rng.choice(ITEMS[field][LANG_IDX[lang]]))
    if part == "event":
        return rng.choice(EVENT_Q[lang]).format(e=rng.choice(EVENTS[lang]), r=rng.choice(RANGES[lang]))
    if part == "advice":
        return rng.choice(ADVICE_Q[lang]).format(d=rng.choice(ADVICE_DAYS[lang]), a=rng.choice(ACTIVITIES[lang]))
    x, y = rng.sample(RASIS[lang], 2)
    return rng.choice(RASI_Q[lang]).format(x=x, y=y)


def chat_example(rng: random.Random, lang: str, split: str) -> dict:
    part = rng.choice(["bye", "topic", "topic", "extra"])
    if part == "bye":
        qs, a = BYE[lang]
        return no_tool(rng, lang, "chat", rng.choice(qs), a, split)
    if part == "topic":
        q = rng.choice(TOPIC_Q[lang]).format(x=rng.choice(TOPICS[lang]))
    else:
        q = rng.choice(OFF_TOPIC_EXTRA[lang])
    return no_tool(rng, lang, "chat", q[0].upper() + q[1:] if lang == "en" else q, OFF_TOPIC[lang], split)


def context_example(rng: random.Random, split: str, romanize: Romanizer) -> dict:
    """A round-2 tool question with a clause in front: a number, or the city."""
    lang = wpick(rng, LANG_WEIGHTS)
    if rng.random() < 0.6:
        ex = make_example_r2(rng, split, romanize, kind=rng.choice(["time", "time", "name", "summary", "clock"]),
                             lang=lang, templates=Q3)
        q = user_text(ex)
        clause = rng.choice(NUMBER_CLAUSES[lang]).format(n=rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20]))
        q = (f"{clause}, {q[0].lower() + q[1:]}" if lang == "en" else f"{clause}, {q}") if rng.random() < 0.75 \
            else f"{q.rstrip('?.')}? {clause}"
        if lang == "en":
            q = q[0].upper() + q[1:]
        return set_user(ex, q)
    # city in the clause: build a question for a known city, then move the
    # city name into the clause and say "there" in the question.
    for _ in range(20):
        ex = make_example_r2(rng, split, romanize, kind=rng.choice(["time", "name", "clock", "summary"]),
                             lang=lang, templates=Q3)
        call = json.loads(next(m["content"] for m in ex["messages"] if m["role"] == "tool_call"))
        if call["city"] == "hyderabad" or "error" in ex["messages"][3]["content"]:
            continue
        q = user_text(ex)
        k = LANG_IDX[lang]
        names = sorted(CITIES[call["city"]][k], key=len, reverse=True)
        if lang == "te":
            forms = [te_lo(n) for n in names] + names
        elif lang == "en":
            forms = [p + n for n in names for p in (" in ", " for ", " at ")] + names
        else:
            forms = [n + s for n in names for s in (" lo", "")]
        form = next((f for f in forms if f in q), None)
        if form is None:            # Tenglish built from a romanized Telugu question
            continue
        cname = names[0]
        rest = tidy(q.replace(form, f" {THERE[lang]}" if lang == "en" else THERE[lang], 1))
        clause = rng.choice(CITY_CLAUSES[lang]).format(cn=cname)
        q = f"{clause}, {rest[0].lower() + rest[1:]}" if lang == "en" else f"{clause}, {rest}"
        return set_user(ex, q[0].upper() + q[1:] if lang == "en" else q)
    return make_example_r2(rng, split, romanize, templates=Q3)


def short_example(rng: random.Random, split: str, romanize: Romanizer) -> dict:
    """Genitive dates ("repati panchangam") and "this evening"."""
    lang = rng.choice(["te", "tl", "en"])
    ex = make_example_r2(rng, split, romanize, kind=rng.choice(["summary", "summary", "time", "name"]),
                         lang=lang, templates=Q3)
    q = user_text(ex)
    if lang == "en":
        if re.search(r"\btoday\b", q):
            q = re.sub(r"\btoday\b", rng.choice(TODAY_EN), q, count=1)
        return set_user(ex, q)
    for a, b in GENITIVE[lang]:
        if re.search(rf"(^|\s){re.escape(a)}(\s|$)", q):
            return set_user(ex, re.sub(rf"(^|\s){re.escape(a)}(?=\s|$)", rf"\g<1>{b}", q, count=1))
    return ex


KINDS3 = [("round2", 66), ("decline", 9), ("chat", 6), ("unknown_city", 5), ("context", 6),
          ("multi", 4), ("short", 4)]
TYPO_RATE = 0.08


def make_example(rng: random.Random, split: str, romanize: Romanizer) -> dict:
    kind = wpick(rng, KINDS3)
    lang = wpick(rng, LANG_WEIGHTS)
    if kind == "decline":
        ex = no_tool(rng, lang, "decline", decline_question(rng, lang), DECLINE[lang][1], split)
    elif kind == "chat":
        ex = chat_example(rng, lang, split)
    elif kind == "unknown_city":
        ex = make_example_r2(rng, split, romanize, kind="unknown_city", lang=lang, templates=Q3,
                             unknown_cities=ALL_UNKNOWN)
    elif kind == "context":
        ex = context_example(rng, split, romanize)
    elif kind == "multi":
        ex = make_example_r2(rng, split, romanize, kind=rng.choice(["multi_time", "multi_name"]),
                             lang=lang, templates=Q3)
    elif kind == "short":
        ex = short_example(rng, split, romanize)
    else:
        ex = make_example_r2(rng, split, romanize, templates=Q3)
    ex["round3"] = kind
    if rng.random() < TYPO_RATE and any(m["role"] == "tool_call" for m in ex["messages"]):
        set_user(ex, misspell(user_text(ex), rng))
        ex["typo"] = True
    return ex


def _chunk(args):
    seed, n, split = args
    rng = random.Random(seed)
    romanize = Romanizer(seed=seed)
    return [make_example(rng, split, romanize) for _ in range(n)]


def build(n_train: int = 45_000, n_val: int = 1000, workers: int = 8) -> dict:
    """Train and validation sets; validation uses only "seen" templates here,
    since round 3's point is the hand-written test."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = {"train": [(3000 + i, 1000, "seen") for i in range(n_train // 1000)],
            "val": [(930_001 + i, 500, "seen") for i in range(n_val // 500)]}
    from telugu_llm.eval.questions import QUESTIONS
    norm = lambda q: re.sub(r"[\s?.!,]+", " ", q.lower()).strip()
    test_qs = {norm(q[2]) for q in QUESTIONS}
    counts = {}
    with Pool(workers) as pool:
        for name, chunks in jobs.items():
            rows = [ex for part in pool.map(_chunk, chunks) for ex in part]
            n0 = len(rows)
            rows = [ex for ex in rows if norm(user_text(ex)) not in test_qs]
            counts[f"{name}_dropped_as_test_questions"] = n0 - len(rows)
            with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for ex in rows:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            counts[name] = len(rows)
    return counts


if __name__ == "__main__":
    import time
    t = time.time()
    print(build(), f"{time.time() - t:.0f}s")
