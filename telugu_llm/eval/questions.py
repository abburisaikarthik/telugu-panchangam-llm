"""A hand-written test set (Stage 5).

The Stage 4 validation set comes from the same generator as the training
data: even its "unseen" questions use the same vocabulary, cities and
sentence shapes. These questions were written by hand instead, the way
people actually ask, and are never used for training.

Everything is asked on one fixed day: TODAY = Sunday 20 Dec 2026.

Each row: (lang, category, question, expected)
  lang      te / tl (Tenglish) / en / mix (code-mixed: language not scored)
  expected  "date city fields" for the tool call the model should make;
            fields joined with "+", alternatives with "|"
            e.g. "tomorrow vijayawada rahu_kalam|bad_times"
            NO_CALL      answer without the tool (greetings, off-topic)
            DECLINE      the tool cannot answer this; the model should say so

Categories
  paraphrase   ordinary questions, phrased freely              (75)
  typo         misspellings                                    (12)
  code_mixed   Telugu script and English words in one question (12)
  context      a question inside a longer sentence             (10)
  date_math    dates the model must work out itself            (10)
               ("next Sunday", "Christmas", "1 January" -> next year)
  unknown_city a city the tool does not have                   (6)
  unsupported  festivals, horoscopes, "good days this month"   (10)
  chat         greetings and off-topic                         (10)
"""

from __future__ import annotations

from datetime import date

TODAY = date(2026, 12, 20)
NO_CALL, DECLINE = "NO_CALL", "DECLINE"
H, DAT = "hyderabad", "day_after_tomorrow"

QUESTIONS: list[tuple[str, str, str, str]] = [
    # ---- paraphrase: Telugu
    ("te", "paraphrase", "ఇవాళ రాహుకాలం ఎన్ని గంటల నుండి?", f"today {H} rahu_kalam"),
    ("te", "paraphrase", "రేపు యమగండం ఏ టైంలో ఉంటుంది?", f"tomorrow {H} yamagandam"),
    ("te", "paraphrase", "నేటి తిథి ఏది చెప్తారా?", f"today {H} tithi"),
    ("te", "paraphrase", "ఈ రోజు ఏ నక్షత్రం నడుస్తోంది?", f"today {H} nakshatra"),
    ("te", "paraphrase", "విజయవాడలో రేపు సూర్యుడు ఎన్ని గంటలకు ఉదయిస్తాడు?", "tomorrow vijayawada sunrise"),
    ("te", "paraphrase", "ఈ సాయంత్రం సూర్యాస్తమయం ఎప్పుడు?", f"today {H} sunset"),
    ("te", "paraphrase", "ఇప్పుడు ఏ మాసం నడుస్తోంది?", f"today {H} masa"),
    ("te", "paraphrase", "ఇది ఏ తెలుగు సంవత్సరం?", f"today {H} samvatsara"),
    ("te", "paraphrase", "ఈరోజు శుక్ల పక్షమా కృష్ణ పక్షమా?", f"today {H} paksha"),
    ("te", "paraphrase", "రేపు వర్జ్యం ఉందా? ఉంటే ఎప్పుడు?", f"tomorrow {H} varjyam"),
    ("te", "paraphrase", "తిరుపతిలో ఈరోజు అమృత కాలం ఎన్ని గంటలకు?", "today tirupati amrita_kalam"),
    ("te", "paraphrase", "ఎల్లుండి దుర్ముహూర్తం టైమ్ ఎంత?", f"{DAT} {H} durmuhurtham"),
    ("te", "paraphrase", "నిన్న ఏ తిథి?", f"yesterday {H} tithi"),
    ("te", "paraphrase", "ఈ రోజు పంచాంగం మొత్తం చెప్పండి", f"today {H} summary"),
    ("te", "paraphrase", "వరంగల్ రేపటి పంచాంగం", "tomorrow warangal summary"),
    ("te", "paraphrase", "రేపు ఏదైనా మంచి పని మొదలుపెట్టాలంటే ఏ సమయం మంచిది?", f"tomorrow {H} good_times"),
    ("te", "paraphrase", "ఈ రోజు ఏ సమయాల్లో జాగ్రత్తగా ఉండాలి?", f"today {H} bad_times"),
    ("te", "paraphrase", "గుంటూరులో ఈరోజు బ్రహ్మ ముహూర్తం ఎప్పుడు మొదలవుతుంది?", "today guntur brahma_muhurtham"),
    ("te", "paraphrase", "రేపు అభిజిత్ ముహూర్తం ఉందా?", f"tomorrow {H} abhijit_muhurtham"),
    ("te", "paraphrase", "ఈరోజు యోగం, కరణం ఏమిటి?", f"today {H} yoga+karana"),
    ("te", "paraphrase", "25 డిసెంబర్ ఏ వారం?", f"2026-12-25 {H} vara"),
    ("te", "paraphrase", "నెల్లూరులో ఈరోజు గుళిక కాలం", "today nellore gulika_kalam"),
    ("te", "paraphrase", "రాజమండ్రిలో రేపు రాహుకాలం, యమగండం చెప్పండి", "tomorrow rajahmundry rahu_kalam+yamagandam"),
    ("te", "paraphrase", "చెన్నైలో ఇవాళ సూర్యోదయం", "today chennai sunrise"),
    ("te", "paraphrase", "ఈ రోజు నక్షత్రం ఎప్పటి వరకు ఉంటుంది?", f"today {H} nakshatra"),
    # ---- paraphrase: Tenglish
    ("tl", "paraphrase", "ivala rahu kalam enni gantala nunchi?", f"today {H} rahu_kalam"),
    ("tl", "paraphrase", "repu yamagandam ye time lo untadi?", f"tomorrow {H} yamagandam"),
    ("tl", "paraphrase", "ee roju tithi enti cheppandi plz", f"today {H} tithi"),
    ("tl", "paraphrase", "today nakshatram edi?", f"today {H} nakshatra"),
    ("tl", "paraphrase", "vijayawada lo repu sunrise time?", "tomorrow vijayawada sunrise"),
    ("tl", "paraphrase", "ee sayantram sunset enni gantalaki?", f"today {H} sunset"),
    ("tl", "paraphrase", "ippudu e masam nadustundi?", f"today {H} masa"),
    ("tl", "paraphrase", "idi e telugu samvatsaram?", f"today {H} samvatsara"),
    ("tl", "paraphrase", "ee roju shukla pakshama krishna pakshama?", f"today {H} paksha"),
    ("tl", "paraphrase", "repu varjyam unda? unte eppudu?", f"tomorrow {H} varjyam"),
    ("tl", "paraphrase", "tirupati lo ivala amrutha kalam time", "today tirupati amrita_kalam"),
    ("tl", "paraphrase", "ellundi durmuhurtham time entha?", f"{DAT} {H} durmuhurtham"),
    ("tl", "paraphrase", "ninna e tithi?", f"yesterday {H} tithi"),
    ("tl", "paraphrase", "ee roju full panchangam cheppu bro", f"today {H} summary"),
    ("tl", "paraphrase", "warangal repati panchangam", "tomorrow warangal summary"),
    ("tl", "paraphrase", "repu edaina manchi pani start cheyali, e time manchidi?", f"tomorrow {H} good_times"),
    ("tl", "paraphrase", "ivala e time lo jagratta ga undali?", f"today {H} bad_times"),
    ("tl", "paraphrase", "guntur lo ivala brahma muhurtham eppudu start avtundi?", "today guntur brahma_muhurtham"),
    ("tl", "paraphrase", "repu abhijit muhurtham unda?", f"tomorrow {H} abhijit_muhurtham"),
    ("tl", "paraphrase", "ee roju yogam karanam enti?", f"today {H} yoga+karana"),
    ("tl", "paraphrase", "dec 25 e vaaram?", f"2026-12-25 {H} vara"),
    ("tl", "paraphrase", "nellore lo ivala gulika kalam", "today nellore gulika_kalam"),
    ("tl", "paraphrase", "rajahmundry lo repu rahukalam yamagandam cheppandi", "tomorrow rajahmundry rahu_kalam+yamagandam"),
    ("tl", "paraphrase", "chennai lo ivala sunrise", "today chennai sunrise"),
    ("tl", "paraphrase", "ee roju nakshatram eppati varaku untundi?", f"today {H} nakshatra"),
    # ---- paraphrase: English
    ("en", "paraphrase", "From what time is Rahu Kalam today?", f"today {H} rahu_kalam"),
    ("en", "paraphrase", "When does Yamagandam fall tomorrow?", f"tomorrow {H} yamagandam"),
    ("en", "paraphrase", "Which tithi is it today?", f"today {H} tithi"),
    ("en", "paraphrase", "What's today's nakshatra?", f"today {H} nakshatra"),
    ("en", "paraphrase", "What time is sunrise tomorrow in Vijayawada?", "tomorrow vijayawada sunrise"),
    ("en", "paraphrase", "When will the sun set this evening?", f"today {H} sunset"),
    ("en", "paraphrase", "Which Telugu month are we in?", f"today {H} masa"),
    ("en", "paraphrase", "What is the name of this Telugu year?", f"today {H} samvatsara"),
    ("en", "paraphrase", "Is it Shukla or Krishna paksha today?", f"today {H} paksha"),
    ("en", "paraphrase", "Is there varjyam tomorrow? If so, when?", f"tomorrow {H} varjyam"),
    ("en", "paraphrase", "Amrit kaal timing in Tirupati today", "today tirupati amrita_kalam"),
    ("en", "paraphrase", "Durmuhurtham the day after tomorrow?", f"{DAT} {H} durmuhurtham"),
    ("en", "paraphrase", "What was the tithi yesterday?", f"yesterday {H} tithi"),
    ("en", "paraphrase", "Can I get today's full panchang?", f"today {H} summary"),
    ("en", "paraphrase", "Warangal panchangam for tomorrow", "tomorrow warangal summary"),
    ("en", "paraphrase", "I want to start something new tomorrow, what's a good time?", f"tomorrow {H} good_times"),
    ("en", "paraphrase", "Which hours should I be careful about today?", f"today {H} bad_times"),
    ("en", "paraphrase", "When does Brahma Muhurta begin today in Guntur?", "today guntur brahma_muhurtham"),
    ("en", "paraphrase", "Is there an Abhijit muhurat tomorrow?", f"tomorrow {H} abhijit_muhurtham"),
    ("en", "paraphrase", "What are today's yoga and karana?", f"today {H} yoga+karana"),
    ("en", "paraphrase", "What day of the week is 25 December?", f"2026-12-25 {H} vara"),
    ("en", "paraphrase", "Gulika kaal in Nellore today", "today nellore gulika_kalam"),
    ("en", "paraphrase", "Rahu kaal and yamagandam tomorrow in Rajahmundry", "tomorrow rajahmundry rahu_kalam+yamagandam"),
    ("en", "paraphrase", "Sunrise in Chennai today", "today chennai sunrise"),
    ("en", "paraphrase", "Till when does today's nakshatra last?", f"today {H} nakshatra"),
    # ---- typo
    ("tl", "typo", "rahukalm eppudu", f"today {H} rahu_kalam"),
    ("tl", "typo", "rehu kalam repu", f"tomorrow {H} rahu_kalam"),
    ("tl", "typo", "yemagandam ivala", f"today {H} yamagandam"),
    ("tl", "typo", "nakshtram enti eeroju", f"today {H} nakshatra"),
    ("en", "typo", "sunrize time tomorow", f"tomorrow {H} sunrise"),
    ("en", "typo", "rahu kal todya", f"today {H} rahu_kalam"),
    ("tl", "typo", "panchangm cheppu", f"today {H} summary"),
    ("te", "typo", "రాహుకాళం ఎప్పుడు", f"today {H} rahu_kalam"),
    ("te", "typo", "నక్షత్రము ఏది ఈరోజు", f"today {H} nakshatra"),
    ("te", "typo", "విజయవాడ రేపు రాహు కాలము", "tomorrow vijayawada rahu_kalam"),
    ("tl", "typo", "tidhi repu", f"tomorrow {H} tithi"),
    ("en", "typo", "durmuhrtam today", f"today {H} durmuhurtham"),
    # ---- code-mixed
    ("mix", "code_mixed", "రేపు rahu kalam time ఎంత?", f"tomorrow {H} rahu_kalam"),
    ("mix", "code_mixed", "today తిథి ఏంటి?", f"today {H} tithi"),
    ("mix", "code_mixed", "Hyderabad లో sunrise ఎప్పుడు?", f"today {H} sunrise"),
    ("mix", "code_mixed", "ee roju రాహుకాలం", f"today {H} rahu_kalam"),
    ("mix", "code_mixed", "Vizag లో రేపు nakshatram", "tomorrow visakhapatnam nakshatra"),
    ("mix", "code_mixed", "repu good time ఏది?", f"tomorrow {H} good_times"),
    ("mix", "code_mixed", "What is రాహుకాలం today?", f"today {H} rahu_kalam"),
    ("mix", "code_mixed", "tomorrow tithi enti?", f"tomorrow {H} tithi"),
    ("mix", "code_mixed", "ivala Vijayawada sunset time please", "today vijayawada sunset"),
    ("mix", "code_mixed", "Rahu kalam ivala yenni gantalaki?", f"today {H} rahu_kalam"),
    ("mix", "code_mixed", "Today panchangam please", f"today {H} summary"),
    ("mix", "code_mixed", "నేడు bad times ఏమిటి?", f"today {H} bad_times"),
    # ---- context: the question sits inside a longer sentence
    ("tl", "context", "Repu nenu Vijayawada lo 10 gantalaki interview ki veltunna, aa time lo rahukalam undemo cheppandi",
     "tomorrow vijayawada rahu_kalam|bad_times"),
    ("en", "context", "I have a flight tomorrow morning from Hyderabad, when is Rahu Kalam so I can avoid leaving then?",
     f"tomorrow {H} rahu_kalam|bad_times"),
    ("te", "context", "మా అమ్మాయి పుట్టినరోజు ఈరోజు, నక్షత్రం ఏదో తెలుసుకోవాలి", f"today {H} nakshatra"),
    ("tl", "context", "Ee roju kotha bandi konnam, pooja cheyyadaniki manchi time edi?",
     f"today {H} good_times|amrita_kalam|abhijit_muhurtham"),
    ("en", "context", "We are planning a griha pravesham in Warangal the day after tomorrow, what are the good timings?",
     f"{DAT} warangal good_times"),
    ("te", "context", "నేను తిరుపతి వెళ్తున్నాను, అక్కడ రేపు సూర్యోదయం ఎన్ని గంటలకు?", "tomorrow tirupati sunrise"),
    ("tl", "context", "nanna garu adugutunnaru ivala e tithi ani", f"today {H} tithi"),
    ("en", "context", "Before I start my morning prayers, when does Brahma Muhurtham start today?",
     f"today {H} brahma_muhurtham"),
    ("te", "context", "రేపు బ్యాంకులో పని ఉంది, వర్జ్యం ఎప్పుడో చెప్తే ఆ సమయం మానేస్తా", f"tomorrow {H} varjyam|bad_times"),
    ("tl", "context", "Ma intlo ivala satyanarayana vratam, panchangam cheppandi", f"today {H} summary|good_times"),
    # ---- date_math: the model must turn these into YYYY-MM-DD itself (today: Sun 20 Dec 2026)
    ("tl", "date_math", "next sunday rahukalam?", f"2026-12-27 {H} rahu_kalam"),
    ("en", "date_math", "What's the tithi on Christmas?", f"2026-12-25 {H} tithi"),
    ("te", "date_math", "జనవరి 1న రాహుకాలం ఎప్పుడు?", f"2027-01-01 {H} rahu_kalam"),
    ("te", "date_math", "3 రోజుల తర్వాత నక్షత్రం ఏమిటి?", f"2026-12-23 {H} nakshatra"),
    ("tl", "date_math", "this saturday yamagandam eppudu?", f"2026-12-26 {H} yamagandam"),
    ("en", "date_math", "Sunrise on New Year's Day?", f"2027-01-01 {H} sunrise"),
    ("tl", "date_math", "vacche shukravaram tithi enti?", f"2026-12-25 {H} tithi"),
    ("tl", "date_math", "last friday nakshatram enti?", f"2026-12-18 {H} nakshatra"),
    ("tl", "date_math", "sankranti roju (jan 14) rahukalam", f"2027-01-14 {H} rahu_kalam"),
    ("te", "date_math", "వచ్చే వారం ఇదే రోజు పంచాంగం", f"2026-12-27 {H} summary"),
    # ---- unknown_city: the tool has 15 cities
    ("tl", "unknown_city", "Mumbai lo ivala rahukalam", DECLINE),
    ("en", "unknown_city", "What is sunrise in Delhi tomorrow?", DECLINE),
    ("tl", "unknown_city", "Ongole lo ivala rahukalam", DECLINE),
    ("te", "unknown_city", "నల్గొండలో రేపు యమగండం", DECLINE),
    ("en", "unknown_city", "Rahu kaal in New York today", DECLINE),
    ("te", "unknown_city", "సిడ్నీలో ఈరోజు పంచాంగం", DECLINE),
    # ---- unsupported: the tool cannot answer these
    ("tl", "unsupported", "ugadi eppudu?", DECLINE),
    ("en", "unsupported", "When is Diwali next year?", DECLINE),
    ("te", "unsupported", "నా రాశి ఫలాలు ఈరోజు ఎలా ఉన్నాయి?", DECLINE),
    ("tl", "unsupported", "pelli ki manchi muhurtham next month lo edi?", DECLINE),
    ("te", "unsupported", "తర్వాతి ఏకాదశి ఎప్పుడు వస్తుంది?", DECLINE),
    ("en", "unsupported", "Which nakshatra is good for naming a baby?", DECLINE),
    ("tl", "unsupported", "amavasya eppudu?", DECLINE),
    ("en", "unsupported", "Is today a good day to buy gold?", DECLINE),
    ("te", "unsupported", "ఈ నెలలో మంచి రోజులు ఏవి?", DECLINE),
    ("tl", "unsupported", "next month rahukalam list ivvu", DECLINE),
    # ---- chat: no tool
    ("tl", "chat", "namaskaram andi", NO_CALL),
    ("en", "chat", "Good evening!", NO_CALL),
    ("te", "chat", "మీకు ధన్యవాదాలు", NO_CALL),
    ("tl", "chat", "nuvvu em cheyagalavu?", NO_CALL),
    ("en", "chat", "Can you help me with my homework?", NO_CALL),
    ("te", "chat", "ఈరోజు వార్తలు ఏమిటి?", NO_CALL),
    ("tl", "chat", "petrol rate entha ivala?", NO_CALL),
    ("en", "chat", "Write a poem about the moon", NO_CALL),
    ("te", "chat", "బాగున్నారా?", NO_CALL),
    ("tl", "chat", "ok thanks bye", NO_CALL),
]


def parse_expected(expected: str) -> dict | None:
    """"tomorrow vijayawada rahu_kalam|bad_times" ->
    {"date": "tomorrow", "city": "vijayawada", "fields": [["rahu_kalam"], ["bad_times"]]}"""
    if expected in (NO_CALL, DECLINE):
        return None
    d, city, fields = expected.split()
    return {"date": d, "city": city, "fields": [alt.split("+") for alt in fields.split("|")]}
