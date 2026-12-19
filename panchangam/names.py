"""Names of every Panchangam element, as (English, Telugu) pairs.

Index 0 of each list is the first element of the cycle.
"""

TITHIS = [  # 15 names; paksha decides Pournami vs Amavasya for the 15th
    ("Padyami", "పాడ్యమి"),
    ("Vidiya", "విదియ"),
    ("Tadiya", "తదియ"),
    ("Chavithi", "చవితి"),
    ("Panchami", "పంచమి"),
    ("Shashti", "షష్ఠి"),
    ("Saptami", "సప్తమి"),
    ("Ashtami", "అష్టమి"),
    ("Navami", "నవమి"),
    ("Dashami", "దశమి"),
    ("Ekadashi", "ఏకాదశి"),
    ("Dwadashi", "ద్వాదశి"),
    ("Trayodashi", "త్రయోదశి"),
    ("Chaturdashi", "చతుర్దశి"),
    ("Pournami", "పౌర్ణమి"),
]
AMAVASYA = ("Amavasya", "అమావాస్య")

PAKSHAS = [
    ("Shukla Paksha", "శుక్ల పక్షం"),
    ("Krishna Paksha", "కృష్ణ పక్షం"),
]

NAKSHATRAS = [
    ("Ashwini", "అశ్విని"),
    ("Bharani", "భరణి"),
    ("Krittika", "కృత్తిక"),
    ("Rohini", "రోహిణి"),
    ("Mrigashira", "మృగశిర"),
    ("Ardra", "ఆర్ద్ర"),
    ("Punarvasu", "పునర్వసు"),
    ("Pushyami", "పుష్యమి"),
    ("Ashlesha", "ఆశ్లేష"),
    ("Makha", "మఖ"),
    ("Pubba", "పుబ్బ"),
    ("Uttara", "ఉత్తర"),
    ("Hasta", "హస్త"),
    ("Chitta", "చిత్త"),
    ("Swati", "స్వాతి"),
    ("Vishakha", "విశాఖ"),
    ("Anuradha", "అనూరాధ"),
    ("Jyeshtha", "జ్యేష్ఠ"),
    ("Moola", "మూల"),
    ("Purvashadha", "పూర్వాషాఢ"),
    ("Uttarashadha", "ఉత్తరాషాఢ"),
    ("Shravanam", "శ్రవణం"),
    ("Dhanishta", "ధనిష్ఠ"),
    ("Shatabhisham", "శతభిషం"),
    ("Purvabhadra", "పూర్వాభాద్ర"),
    ("Uttarabhadra", "ఉత్తరాభాద్ర"),
    ("Revati", "రేవతి"),
]

YOGAS = [
    ("Vishkambha", "విష్కంభం"),
    ("Preeti", "ప్రీతి"),
    ("Ayushman", "ఆయుష్మాన్"),
    ("Saubhagya", "సౌభాగ్యం"),
    ("Shobhana", "శోభనం"),
    ("Atiganda", "అతిగండం"),
    ("Sukarma", "సుకర్మ"),
    ("Dhriti", "ధృతి"),
    ("Shoola", "శూలం"),
    ("Ganda", "గండం"),
    ("Vriddhi", "వృద్ధి"),
    ("Dhruva", "ధ్రువం"),
    ("Vyaghata", "వ్యాఘాతం"),
    ("Harshana", "హర్షణం"),
    ("Vajra", "వజ్రం"),
    ("Siddhi", "సిద్ధి"),
    ("Vyatipata", "వ్యతీపాతం"),
    ("Variyan", "వరీయాన్"),
    ("Parigha", "పరిఘ"),
    ("Shiva", "శివం"),
    ("Siddha", "సిద్ధం"),
    ("Sadhya", "సాధ్యం"),
    ("Shubha", "శుభం"),
    ("Shukla", "శుక్లం"),
    ("Brahma", "బ్రహ్మం"),
    ("Aindra", "ఐంద్రం"),
    ("Vaidhriti", "వైధృతి"),
]

# The 7 "movable" karanas repeat 8 times; 4 "fixed" ones fill the ends.
KARANAS_MOVABLE = [
    ("Bava", "బవ"),
    ("Balava", "బాలవ"),
    ("Kaulava", "కౌలవ"),
    ("Taitila", "తైతుల"),
    ("Garaja", "గరజి"),
    ("Vanija", "వణిజ"),
    ("Vishti", "విష్టి"),
]
KARANA_KIMSTUGHNA = ("Kimstughna", "కింస్తుఘ్నం")
KARANAS_FIXED_END = [
    ("Shakuni", "శకుని"),
    ("Chatushpada", "చతుష్పాద"),
    ("Nagava", "నాగవం"),
]

VARAS = [  # index 0 = Sunday
    ("Sunday", "ఆదివారం"),
    ("Monday", "సోమవారం"),
    ("Tuesday", "మంగళవారం"),
    ("Wednesday", "బుధవారం"),
    ("Thursday", "గురువారం"),
    ("Friday", "శుక్రవారం"),
    ("Saturday", "శనివారం"),
]

MASAS = [  # lunar months, amanta reckoning, index 0 = Chaitra
    ("Chaitra", "చైత్రం"),
    ("Vaishakha", "వైశాఖం"),
    ("Jyeshtha", "జ్యేష్ఠం"),
    ("Ashadha", "ఆషాఢం"),
    ("Shravana", "శ్రావణం"),
    ("Bhadrapada", "భాద్రపదం"),
    ("Ashwayuja", "ఆశ్వయుజం"),
    ("Kartika", "కార్తీకం"),
    ("Margashira", "మార్గశిరం"),
    ("Pushya", "పుష్యం"),
    ("Magha", "మాఘం"),
    ("Phalguna", "ఫాల్గుణం"),
]

RITUS = [  # each ritu spans two lunar months, starting with Chaitra
    ("Vasanta", "వసంత ఋతువు"),
    ("Grishma", "గ్రీష్మ ఋతువు"),
    ("Varsha", "వర్ష ఋతువు"),
    ("Sharad", "శరదృతువు"),
    ("Hemanta", "హేమంత ఋతువు"),
    ("Shishira", "శిశిర ఋతువు"),
]

AYANAS = [
    ("Uttarayanam", "ఉత్తరాయణం"),
    ("Dakshinayanam", "దక్షిణాయనం"),
]

RASHIS = [
    ("Mesha", "మేషం"),
    ("Vrishabha", "వృషభం"),
    ("Mithuna", "మిథునం"),
    ("Karkataka", "కర్కాటకం"),
    ("Simha", "సింహం"),
    ("Kanya", "కన్య"),
    ("Tula", "తుల"),
    ("Vrischika", "వృశ్చికం"),
    ("Dhanus", "ధనుస్సు"),
    ("Makara", "మకరం"),
    ("Kumbha", "కుంభం"),
    ("Meena", "మీనం"),
]

SAMVATSARAS = [  # 60-year cycle, index 0 = Prabhava
    ("Prabhava", "ప్రభవ"), ("Vibhava", "విభవ"), ("Shukla", "శుక్ల"),
    ("Pramoduta", "ప్రమోదూత"), ("Prajotpatti", "ప్రజోత్పత్తి"), ("Angirasa", "ఆంగీరస"),
    ("Shrimukha", "శ్రీముఖ"), ("Bhava", "భావ"), ("Yuva", "యువ"),
    ("Dhatu", "ధాత"), ("Ishvara", "ఈశ్వర"), ("Bahudhanya", "బహుధాన్య"),
    ("Pramadi", "ప్రమాది"), ("Vikrama", "విక్రమ"), ("Vrisha", "వృష"),
    ("Chitrabhanu", "చిత్రభాను"), ("Svabhanu", "స్వభాను"), ("Tarana", "తారణ"),
    ("Parthiva", "పార్థివ"), ("Vyaya", "వ్యయ"), ("Sarvajit", "సర్వజిత్"),
    ("Sarvadhari", "సర్వధారి"), ("Virodhi", "విరోధి"), ("Vikriti", "వికృతి"),
    ("Khara", "ఖర"), ("Nandana", "నందన"), ("Vijaya", "విజయ"),
    ("Jaya", "జయ"), ("Manmatha", "మన్మథ"), ("Durmukhi", "దుర్ముఖి"),
    ("Hevilambi", "హేవిళంబి"), ("Vilambi", "విళంబి"), ("Vikari", "వికారి"),
    ("Sharvari", "శార్వరి"), ("Plava", "ప్లవ"), ("Shubhakrit", "శుభకృత్"),
    ("Shobhakrit", "శోభకృత్"), ("Krodhi", "క్రోధి"), ("Vishvavasu", "విశ్వావసు"),
    ("Parabhava", "పరాభవ"), ("Plavanga", "ప్లవంగ"), ("Kilaka", "కీలక"),
    ("Saumya", "సౌమ్య"), ("Sadharana", "సాధారణ"), ("Virodhikrit", "విరోధికృత్"),
    ("Paridhavi", "పరీధావి"), ("Pramadicha", "ప్రమాదీచ"), ("Ananda", "ఆనంద"),
    ("Rakshasa", "రాక్షస"), ("Nala", "నల"), ("Pingala", "పింగళ"),
    ("Kalayukti", "కాళయుక్తి"), ("Siddharthi", "సిద్ధార్థి"), ("Raudri", "రౌద్రి"),
    ("Durmati", "దుర్మతి"), ("Dundubhi", "దుందుభి"), ("Rudhirodgari", "రుధిరోద్గారి"),
    ("Raktakshi", "రక్తాక్షి"), ("Krodhana", "క్రోధన"), ("Akshaya", "అక్షయ"),
]

# Labels for the time windows, used by the CLI and later by the model's answers.
TIMINGS = {
    "rahu_kalam": ("Rahu Kalam", "రాహుకాలం"),
    "yamagandam": ("Yamagandam", "యమగండం"),
    "gulika_kalam": ("Gulika Kalam", "గుళిక కాలం"),
    "durmuhurtham": ("Durmuhurtham", "దుర్ముహూర్తం"),
    "varjyam": ("Varjyam", "వర్జ్యం"),
    "abhijit_muhurtham": ("Abhijit Muhurtham", "అభిజిత్ ముహూర్తం"),
    "amrita_kalam": ("Amrita Kalam", "అమృత ఘడియలు"),
    "brahma_muhurtham": ("Brahma Muhurtham", "బ్రహ్మ ముహూర్తం"),
}
