# Stage 5 evaluation

Hand-written questions asked on Sun 20 Dec 2026; 300 Stage 4 validation conversations. Greedy decoding.

## Overview

**Correct**: the final answer has every true time and name, and no invented time. **Right call**: date, city and fields all right. **Declined**: says it cannot answer (unknown city, unsupported question).

| | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|
| Hand-written: correct answer | 79% | 70% | 17% |
| Hand-written: right tool call | 76% | 69% | 0% |
| Hand-written: declined when it should | 19% | 38% | 31% |
| Hand-written: no tool for chit-chat | 60% | 60% | 70% |
| Hand-written: right language | 99% | 99% | 100% |
| Validation, seen phrasings: correct | 99% | 98% | 21% |
| Validation, unseen phrasings: correct | 95% | 94% | 15% |

## Hand-written questions by category

**Correct answer**

| Category | n | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|---:|
| paraphrase | 75 | 87% | 83% | 20% |
| typo | 12 | 75% | 50% | 17% |
| code_mixed | 12 | 100% | 100% | 25% |
| context | 10 | 80% | 30% | 0% |
| date_math | 10 | 0% | 0% | 0% |

**Right tool call**

| Category | n | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|---:|
| paraphrase | 75 | 85% | 81% | 0% |
| typo | 12 | 75% | 50% | 0% |
| code_mixed | 12 | 100% | 100% | 0% |
| context | 10 | 50% | 30% | 0% |
| date_math | 10 | 0% | 0% | 0% |

**By language** (correct answer, hand-written questions with a tool answer)

| Language | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|
| te | 79% | 62% | 18% |
| tl | 72% | 65% | 15% |
| en | 79% | 73% | 15% |
| mix | 100% | 100% | 25% |

## Language ability after fine-tuning

Loss on held-out pretraining text (lower is better), same windows for every model.

| Text | small (pretrained) | small + tool | small, no tool |
|---|---:|---:|---:|
| te_sangraha | 3.497 | 6.440 | 9.296 |
| te_sangraha_extra | 3.547 | 6.451 | 9.270 |
| te_wiki | 2.783 | 5.705 | 8.454 |
| en_simplewiki | 2.639 | 5.631 | 7.688 |
| te_latn_sangraha | 2.727 | 5.924 | 8.037 |
| te_romanized | 3.141 | 6.276 | 8.081 |
| panchangam | 0.220 | 4.047 | 5.748 |

## Speed (small + tool)

The same 20 questions on each device, batch size 1, KV cache.

| | Median per answer | 90th percentile | Tokens/s |
|---|---:|---:|---:|
| GPU | 0.73 s | 1.32 s | 94 |
| CPU | 0.67 s | 1.40 s | 97 |

## Every hand-written question (small + tool)

| | Lang | Category | Question | Tool call | Answer |
|---|---|---|---|---|---|
| ✓ | te | paraphrase | ఇవాళ రాహుకాలం ఎన్ని గంటల నుండి? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో రాహుకాలం 04:23 PM - 05:46 PM. |
| ✓ | te | paraphrase | రేపు యమగండం ఏ టైంలో ఉంటుంది? | `{"date":"tomorrow","city":"hyderabad","fields":["yamagandam"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో యమగండం 10:51 AM - 12:14 PM. |
| ✓ | te | paraphrase | నేటి తిథి ఏది చెప్తారా? | `{"date":"today","city":"visakhapatnam","fields":["tithi"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) విశాఖపట్నంలో తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి 05:37 PM (21 Dec) వరకు. |
| ✓ | te | paraphrase | ఈ రోజు ఏ నక్షత్రం నడుస్తోంది? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో నక్షత్రం: అశ్విని 02:56 PM వరకు, తర్వాత భరణి 01:09 PM (21 Dec) వరకు. |
| ✗ | te | paraphrase | విజయవాడలో రేపు సూర్యుడు ఎన్ని గంటలకు ఉదయిస్తాడు? | `{"date":"tomorrow","city":"vijayawada","fields":["rahu_kalam"]}` | రేపు (21 Dec 2026, సోమవారం) విజయవాడలో రాహుకాలం 07:54 AM - 09:18 AM. |
| ✓ | te | paraphrase | ఈ సాయంత్రం సూర్యాస్తమయం ఎప్పుడు? | `{"date":"today","city":"hyderabad","fields":["sunset"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో సూర్యాస్తమయం 05:46 PM. |
| ✓ | te | paraphrase | ఇప్పుడు ఏ మాసం నడుస్తోంది? | `{"date":"today","city":"hyderabad","fields":["masa"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) మాసం: మార్గశిరం. |
| ✓ | te | paraphrase | ఇది ఏ తెలుగు సంవత్సరం? | `{"date":"today","city":"hyderabad","fields":["samvatsara"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) సంవత్సరం: పరాభవ. |
| ✗ | te | paraphrase | ఈరోజు శుక్ల పక్షమా కృష్ణ పక్షమా? | `{"date":"today","city":"hyderabad","fields":[" శుక్ల పక్షం.` | క్షమించండి, నేను పంచాంగం ప్రశ్నలకు మాత్రమే సమాధానం ఇవ్వగలను. |
| ✓ | te | paraphrase | రేపు వర్జ్యం ఉందా? ఉంటే ఎప్పుడు? | `{"date":"tomorrow","city":"hyderabad","fields":["varjyam"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో వర్జ్యం 11:57 PM - 01:24 AM (22 Dec). |
| ✓ | te | paraphrase | తిరుపతిలో ఈరోజు అమృత కాలం ఎన్ని గంటలకు? | `{"date":"today","city":"tirupati","fields":["amrita_kalam"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) తిరుపతిలో అమృత ఘడియలు 08:03 AM - 09:35 AM. |
| ✓ | te | paraphrase | ఎల్లుండి దుర్ముహూర్తం టైమ్ ఎంత? | `{"date":"day_after_tomorrow","city":"hyderabad","fields":["durmuhurtham"]}` | ఎల్లుండి (22 Dec 2026, మంగళవారం) హైదరాబాద్‌లో దుర్ముహూర్తం 08:55 AM - 09:39 AM మరియు 10:57 PM - 11:49 PM. |
| ✓ | te | paraphrase | నిన్న ఏ తిథి? | `{"date":"yesterday","city":"hyderabad","fields":["tithi"]}` | నిన్న (19 Dec 2026, శనివారం) హైదరాబాద్‌లో తిథి: దశమి 10:10 PM వరకు, తర్వాత ఏకాదశి 08:15 PM (20 Dec) వరకు. |
| ✓ | te | paraphrase | ఈ రోజు పంచాంగం మొత్తం చెప్పండి | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్ పంచాంగం: ⏎ సంవత్సరం: పరాభవ, మాసం: మార్గశిరం, శుక్ల పక్షం ⏎ తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి ⏎ నక్షత్రం: అశ్వ… |
| ✗ | te | paraphrase | వరంగల్ రేపటి పంచాంగం | `{"date":"today","city":"warangal","fields":["summary"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) వరంగల్ పంచాంగం: ⏎ సంవత్సరం: పరాభవ, మాసం: మార్గశిరం, శుక్ల పక్షం ⏎ తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి ⏎ నక్షత్రం: అశ్విని… |
| ✓ | te | paraphrase | రేపు ఏదైనా మంచి పని మొదలుపెట్టాలంటే ఏ సమయం మంచిది? | `{"date":"tomorrow","city":"hyderabad","fields":["good_times"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో శుభ సమయాలు: ⏎ - బ్రహ్మ ముహూర్తం: 04:58 AM - 05:50 AM ⏎ - అమృత ఘడియలు: 08:42 AM - 10:11 AM ⏎ - అభిజిత్ ముహూర్తం: 11:5… |
| ✗ | te | paraphrase | ఈ రోజు ఏ సమయాల్లో జాగ్రత్తగా ఉండాలి? | `{"date":"today","city":"hyderabad","fields":["varjyam"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో వర్జ్యం 11:06 AM - 12:38 PM మరియు 11:49 PM - 01:18 AM (21 Dec). |
| ✓ | te | paraphrase | గుంటూరులో ఈరోజు బ్రహ్మ ముహూర్తం ఎప్పుడు మొదలవుతుంది? | `{"date":"today","city":"guntur","fields":["brahma_muhurtham"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) గుంటూరులో బ్రహ్మ ముహూర్తం 04:48 AM - 05:39 AM. |
| ✓ | te | paraphrase | రేపు అభిజిత్ ముహూర్తం ఉందా? | `{"date":"tomorrow","city":"hyderabad","fields":["abhijit_muhurtham"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో అభిజిత్ ముహూర్తం 11:52 AM - 12:36 PM. |
| ✓ | te | paraphrase | ఈరోజు యోగం, కరణం ఏమిటి? | `{"date":"today","city":"hyderabad","fields":["yoga","karana"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో యోగం: పరిఘ 08:10 AM వరకు, తర్వాత శివం 05:07 AM (21 Dec) వరకు. ⏎ ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో కరణం: వణి… |
| ✓ | te | paraphrase | 25 డిసెంబర్ ఏ వారం? | `{"date":"2026-12-25","city":"hyderabad","fields":["vara"]}` | 25 Dec 2026 శుక్రవారం. |
| ✓ | te | paraphrase | నెల్లూరులో ఈరోజు గుళిక కాలం | `{"date":"today","city":"nellore","fields":["gulika_kalam"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) నెల్లూరులో గుళిక కాలం 02:57 PM - 04:21 PM. |
| ✓ | te | paraphrase | రాజమండ్రిలో రేపు రాహుకాలం, యమగండం చెప్పండి | `{"date":"tomorrow","city":"rajahmundry","fields":["rahu_kalam","yamagandam"]}` | రేపు (21 Dec 2026, సోమవారం) రాజమహేంద్రవరంలో రాహుకాలం 07:50 AM - 09:14 AM. ⏎ రేపు (21 Dec 2026, సోమవారం) రాజమహేంద్రవరంలో యమగండం 10:37 AM - 12:01 PM. |
| ✓ | te | paraphrase | చెన్నైలో ఇవాళ సూర్యోదయం | `{"date":"today","city":"chennai","fields":["sunrise"]}` | Today, 20 Dec 2026 (Sunday), sunrise in Chennai is at 06:25 AM. |
| ✓ | te | paraphrase | ఈ రోజు నక్షత్రం ఎప్పటి వరకు ఉంటుంది? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో నక్షత్రం: అశ్విని 02:56 PM వరకు, తర్వాత భరణి 01:09 PM (21 Dec) వరకు. |
| ✓ | tl | paraphrase | ivala rahu kalam enni gantala nunchi? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo rahukalam 04:23 PM - 05:46 PM. |
| ✓ | tl | paraphrase | repu yamagandam ye time lo untadi? | `{"date":"tomorrow","city":"hyderabad","fields":["yamagandam"]}` | repu (21 Dec 2026, Monday) Hyderabad lo yamagandam 10:51 AM - 12:14 PM. |
| ✓ | tl | paraphrase | ee roju tithi enti cheppandi plz | `{"date":"today","city":"hyderabad","fields":["tithi"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo tithi: Ekadashi 08:15 PM varaku, taruvata Dwadashi 05:37 PM (21 Dec) varaku. |
| ✓ | tl | paraphrase | today nakshatram edi? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo nakshatram: Ashwini 02:56 PM varaku, taruvata Bharani 01:09 PM (21 Dec) varaku. |
| ✓ | tl | paraphrase | vijayawada lo repu sunrise time? | `{"date":"tomorrow","city":"vijayawada","fields":["sunrise"]}` | repu (21 Dec 2026, Monday) Vijayawada lo suryodayam 06:31 AM. |
| ✓ | tl | paraphrase | ee sayantram sunset enni gantalaki? | `{"date":"today","city":"hyderabad","fields":["sunset"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo suryastamayam 05:46 PM. |
| ✓ | tl | paraphrase | ippudu e masam nadustundi? | `{"date":"today","city":"hyderabad","fields":["masa"]}` | ee roju (20 Dec 2026, Sunday) masam: Margashira. |
| ✓ | tl | paraphrase | idi e telugu samvatsaram? | `{"date":"today","city":"hyderabad","fields":["samvatsara"]}` | ee roju (20 Dec 2026, Sunday) samvatsaram: Parabhava. |
| ✓ | tl | paraphrase | ee roju shukla pakshama krishna pakshama? | `{"date":"today","city":"hyderabad","fields":["paksha"]}` | ee roju (20 Dec 2026, Sunday) paksham: Shukla Paksha. |
| ✓ | tl | paraphrase | repu varjyam unda? unte eppudu? | `{"date":"tomorrow","city":"hyderabad","fields":["varjyam"]}` | repu (21 Dec 2026, Monday) Hyderabad lo varjyam 11:57 PM - 01:24 AM (22 Dec). |
| ✓ | tl | paraphrase | tirupati lo ivala amrutha kalam time | `{"date":"today","city":"tirupati","fields":["amrita_kalam"]}` | ee roju (20 Dec 2026, Sunday) Tirupati lo amrutha ghadiyalu 08:03 AM - 09:35 AM. |
| ✓ | tl | paraphrase | ellundi durmuhurtham time entha? | `{"date":"day_after_tomorrow","city":"hyderabad","fields":["durmuhurtham"]}` | ellundi (22 Dec 2026, Tuesday) Hyderabad lo durmuhurtham 08:55 AM - 09:39 AM mariyu 10:57 PM - 11:49 PM. |
| ✓ | tl | paraphrase | ninna e tithi? | `{"date":"yesterday","city":"hyderabad","fields":["tithi"]}` | ninna (19 Dec 2026, Saturday) Hyderabad lo tithi: Dashami 10:10 PM varaku, taruvata Ekadashi 08:15 PM (20 Dec) varaku. |
| ✓ | tl | paraphrase | ee roju full panchangam cheppu bro | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad panchangam: ⏎ samvatsaram: Parabhava, masam: Margashira, Shukla Paksha ⏎ tithi: Ekadashi 08:15 PM varaku, taruvata Dw… |
| ✗ | tl | paraphrase | warangal repati panchangam | `{"date":"today","city":"warangal","fields":["summary"]}` | ee roju (20 Dec 2026, Sunday) Warangal panchangam: ⏎ samvatsaram: Parabhava, masam: Margashira, Shukla Paksha ⏎ tithi: Ekadashi 08:15 PM varaku, taruvata Dwa… |
| ✓ | tl | paraphrase | repu edaina manchi pani start cheyali, e time manchidi? | `{"date":"tomorrow","city":"hyderabad","fields":["good_times"]}` | repu (21 Dec 2026, Monday) Hyderabad lo manchi samayalu: ⏎ - Brahma Muhurtham: 04:58 AM - 05:50 AM ⏎ - Amrita Kalam: 08:42 AM - 10:11 AM ⏎ - Abhijit Muhurtha… |
| ✓ | tl | paraphrase | ivala e time lo jagratta ga undali? | `{"date":"today","city":"hyderabad","fields":["bad_times"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo varjinchavalasina samayalu: ⏎ - Varjyam: 11:06 AM - 12:38 PM ⏎ - Yamagandam: 12:14 PM - 01:37 PM ⏎ - Gulika Kalam:… |
| ✓ | tl | paraphrase | guntur lo ivala brahma muhurtham eppudu start avtundi? | `{"date":"today","city":"guntur","fields":["brahma_muhurtham"]}` | ee roju (20 Dec 2026, Sunday) Guntur lo brahma muhurtham 04:48 AM - 05:39 AM. |
| ✓ | tl | paraphrase | repu abhijit muhurtham unda? | `{"date":"tomorrow","city":"hyderabad","fields":["abhijit_muhurtham"]}` | repu (21 Dec 2026, Monday) Hyderabad lo abhijit muhurtham 11:52 AM - 12:36 PM. |
| ✗ | tl | paraphrase | ee roju yogam karanam enti? | `{"date":"today","city":"hyderabad","fields":["karana"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo karanam: Vanija 09:18 AM varaku, taruvata Vishti 08:15 PM varaku. |
| ✓ | tl | paraphrase | dec 25 e vaaram? | `{"date":"2026-12-25","city":"hyderabad","fields":["vara"]}` | 25 Dec 2026 Friday. |
| ✓ | tl | paraphrase | nellore lo ivala gulika kalam | `{"date":"today","city":"nellore","fields":["gulika_kalam"]}` | ee roju (20 Dec 2026, Sunday) Nellore lo gulika kalam 02:57 PM - 04:21 PM. |
| ✗ | tl | paraphrase | rajahmundry lo repu rahukalam yamagandam cheppandi | `{"date":"tomorrow","city":"rajahmundry","fields":["yamagandam"]}` | repu (21 Dec 2026, Monday) Rajahmundry lo rahukalam 10:37 AM - 12:01 PM. |
| ✓ | tl | paraphrase | chennai lo ivala sunrise | `{"date":"today","city":"chennai","fields":["sunrise"]}` | ee roju (20 Dec 2026, Sunday) Chennai lo suryodayam 06:25 AM. |
| ✓ | tl | paraphrase | ee roju nakshatram eppati varaku untundi? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo nakshatram: Ashwini 02:56 PM varaku, taruvata Bharani 01:09 PM (21 Dec) varaku. |
| ✓ | en | paraphrase | From what time is Rahu Kalam today? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | Today, 20 Dec 2026 (Sunday), Rahu Kalam in Hyderabad is 04:23 PM - 05:46 PM. |
| ✓ | en | paraphrase | When does Yamagandam fall tomorrow? | `{"date":"tomorrow","city":"hyderabad","fields":["yamagandam"]}` | Tomorrow, 21 Dec 2026 (Monday), Yamagandam in Hyderabad is 10:51 AM - 12:14 PM. |
| ✓ | en | paraphrase | Which tithi is it today? | `{"date":"today","city":"hyderabad","fields":["tithi"]}` | Today, 20 Dec 2026 (Sunday), the tithi in Hyderabad is Ekadashi until 08:15 PM, then Dwadashi until 05:37 PM (21 Dec). |
| ✓ | en | paraphrase | What's today's nakshatra? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | Today, 20 Dec 2026 (Sunday), the nakshatra in Hyderabad is Ashwini until 02:56 PM, then Bharani until 01:09 PM (21 Dec). |
| ✓ | en | paraphrase | What time is sunrise tomorrow in Vijayawada? | `{"date":"tomorrow","city":"vijayawada","fields":["sunrise"]}` | Tomorrow, 21 Dec 2026 (Monday), sunrise in Vijayawada is at 06:31 AM. |
| ✗ | en | paraphrase | When will the sun set this evening? | `{"date":"today","city":"visakhapatnam","fields":["sunset"]}` | Today, 20 Dec 2026 (Sunday), sunset in Visakhapatnam is at 05:27 PM. |
| ✓ | en | paraphrase | Which Telugu month are we in? | `{"date":"today","city":"hyderabad","fields":["masa"]}` | Today, 20 Dec 2026 (Sunday), the Telugu month is Margashira. |
| ✓ | en | paraphrase | What is the name of this Telugu year? | `{"date":"today","city":"hyderabad","fields":["samvatsara"]}` | Today, 20 Dec 2026 (Sunday), the Telugu year is Parabhava. |
| ✗ | en | paraphrase | Is it Shukla or Krishna paksha today? | `{"date":"today","city":"hyderabad","fields":["brahma_muhurtham"]}` | Today, 20 Dec 2026 (Sunday), Brahma Muhurtham in Hyderabad is 04:57 AM - 05:49 AM. |
| ✓ | en | paraphrase | Is there varjyam tomorrow? If so, when? | `{"date":"tomorrow","city":"hyderabad","fields":["varjyam"]}` | Tomorrow, 21 Dec 2026 (Monday), Varjyam in Hyderabad is 11:57 PM - 01:24 AM (22 Dec). |
| ✓ | en | paraphrase | Amrit kaal timing in Tirupati today | `{"date":"today","city":"tirupati","fields":["amrita_kalam"]}` | Today, 20 Dec 2026 (Sunday), Amrita Kalam in Tirupati is 08:03 AM - 09:35 AM. |
| ✓ | en | paraphrase | Durmuhurtham the day after tomorrow? | `{"date":"day_after_tomorrow","city":"hyderabad","fields":["durmuhurtham"]}` | The day after tomorrow, 22 Dec 2026 (Tuesday), Durmuhurtham in Hyderabad is 08:55 AM - 09:39 AM and 10:57 PM - 11:49 PM. |
| ✓ | en | paraphrase | What was the tithi yesterday? | `{"date":"yesterday","city":"hyderabad","fields":["tithi"]}` | Yesterday, 19 Dec 2026 (Saturday), the tithi in Hyderabad is Dashami until 10:10 PM, then Ekadashi until 08:15 PM (20 Dec). |
| ✓ | en | paraphrase | Can I get today's full panchang? | `{"date":"today","city":"hyderabad","fields":["summary"]}` | Today, 20 Dec 2026 (Sunday), panchangam for Hyderabad: ⏎ Year: Parabhava, month: Margashira, Shukla Paksha ⏎ Tithi: Ekadashi until 08:15 PM, then Dwadashi ⏎ … |
| ✓ | en | paraphrase | Warangal panchangam for tomorrow | `{"date":"tomorrow","city":"warangal","fields":["summary"]}` | Tomorrow, 21 Dec 2026 (Monday), panchangam for Warangal: ⏎ Year: Parabhava, month: Margashira, Shukla Paksha ⏎ Tithi: Dwadashi until 05:37 PM, then Trayodash… |
| ✓ | en | paraphrase | I want to start something new tomorrow, what's a good time? | `{"date":"tomorrow","city":"hyderabad","fields":["good_times"]}` | Tomorrow, 21 Dec 2026 (Monday), auspicious times in Hyderabad: ⏎ - Brahma Muhurtham: 04:58 AM - 05:50 AM ⏎ - Amrita Kalam: 08:42 AM - 10:11 AM ⏎ - Abhijit Mu… |
| ✓ | en | paraphrase | Which hours should I be careful about today? | `{"date":"today","city":"hyderabad","fields":["bad_times"]}` | Today, 20 Dec 2026 (Sunday), times to avoid in Hyderabad: ⏎ - Varjyam: 11:06 AM - 12:38 PM ⏎ - Yamagandam: 12:14 PM - 01:37 PM ⏎ - Gulika Kalam: 03:00 PM - 0… |
| ✓ | en | paraphrase | When does Brahma Muhurta begin today in Guntur? | `{"date":"today","city":"guntur","fields":["brahma_muhurtham"]}` | Today, 20 Dec 2026 (Sunday), Brahma Muhurtham in Guntur is 04:48 AM - 05:39 AM. |
| ✓ | en | paraphrase | Is there an Abhijit muhurat tomorrow? | `{"date":"tomorrow","city":"hyderabad","fields":["abhijit_muhurtham"]}` | Tomorrow, 21 Dec 2026 (Monday), Abhijit Muhurtham in Hyderabad is 11:52 AM - 12:36 PM. |
| ✓ | en | paraphrase | What are today's yoga and karana? | `{"date":"today","city":"hyderabad","fields":["yoga","karana"]}` | Today, 20 Dec 2026 (Sunday), the yoga in Hyderabad is Parigha until 08:10 AM, then Shiva until 05:07 AM (21 Dec). ⏎ Today, 20 Dec 2026 (Sunday), the karana i… |
| ✓ | en | paraphrase | What day of the week is 25 December? | `{"date":"2026-12-25","city":"hyderabad","fields":["vara"]}` | 25 Dec 2026 is a Friday. |
| ✓ | en | paraphrase | Gulika kaal in Nellore today | `{"date":"today","city":"nellore","fields":["gulika_kalam"]}` | Today, 20 Dec 2026 (Sunday), Gulika Kalam in Nellore is 02:57 PM - 04:21 PM. |
| ✓ | en | paraphrase | Rahu kaal and yamagandam tomorrow in Rajahmundry | `{"date":"tomorrow","city":"rajahmundry","fields":["rahu_kalam","yamagandam"]}` | Tomorrow, 21 Dec 2026 (Monday), Rahu Kalam in Rajahmundry is 07:50 AM - 09:14 AM. ⏎ Tomorrow, 21 Dec 2026 (Monday), Yamagandam in Rajahmundry is 10:37 AM - 1… |
| ✗ | en | paraphrase | Sunrise in Chennai today | `{"date":"today","city":"chennai","fields":["masa"]}` | Today, 20 Dec 2026 (Sunday), the Telugu month is Margashira. |
| ✓ | en | paraphrase | Till when does today's nakshatra last? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | Today, 20 Dec 2026 (Sunday), the nakshatra in Hyderabad is Ashwini until 02:56 PM, then Bharani until 01:09 PM (21 Dec). |
| ✓ | tl | typo | rahukalm eppudu | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo rahukalam 04:23 PM - 05:46 PM. |
| ✗ | tl | typo | rehu kalam repu | `-` | namaskaram! nenu Telugu panchangam assistant ni. tithi, nakshatram, rahukalam, manchi samayalu adagandi. |
| ✗ | tl | typo | yemagandam ivala | `-` | nenu Telugu panchangam assistant ni. tithi, nakshatram, rahukalam, manchi samayalu adagandi. |
| ✓ | tl | typo | nakshtram enti eeroju | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo nakshatram: Ashwini 02:56 PM varaku, taruvata Bharani 01:09 PM (21 Dec) varaku. |
| ✗ | en | typo | sunrize time tomorow | `{"date":"tomorrow","city":"hyderabad","fields":["vara"]}` | Tomorrow (21 Dec 2026) is Monday. |
| ✓ | en | typo | rahu kal todya | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | Today, 20 Dec 2026 (Sunday), Rahu Kalam in Hyderabad is 04:23 PM - 05:46 PM. |
| ✓ | tl | typo | panchangm cheppu | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad panchangam: ⏎ samvatsaram: Parabhava, masam: Margashira, Shukla Paksha ⏎ tithi: Ekadashi 08:15 PM varaku, taruvata Dw… |
| ✓ | te | typo | రాహుకాళం ఎప్పుడు | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో రాహుకాలం 04:23 PM - 05:46 PM. |
| ✓ | te | typo | నక్షత్రము ఏది ఈరోజు | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో నక్షత్రం: అశ్విని 02:56 PM వరకు, తర్వాత భరణి 01:09 PM (21 Dec) వరకు. |
| ✓ | te | typo | విజయవాడ రేపు రాహు కాలము | `{"date":"tomorrow","city":"vijayawada","fields":["rahu_kalam"]}` | రేపు (21 Dec 2026, సోమవారం) విజయవాడలో రాహుకాలం 07:54 AM - 09:18 AM. |
| ✓ | tl | typo | tidhi repu | `{"date":"tomorrow","city":"hyderabad","fields":["tithi"]}` | repu (21 Dec 2026, Monday) Hyderabad lo tithi: Dwadashi 05:37 PM varaku, taruvata Trayodashi 02:24 PM (22 Dec) varaku. |
| ✓ | en | typo | durmuhrtam today | `{"date":"today","city":"hyderabad","fields":["durmuhurtham"]}` | Today, 20 Dec 2026 (Sunday), Durmuhurtham in Hyderabad is 04:18 PM - 05:02 PM. |
| ✓ | mix | code_mixed | రేపు rahu kalam time ఎంత? | `{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో రాహుకాలం 08:04 AM - 09:28 AM. |
| ✓ | mix | code_mixed | today తిథి ఏంటి? | `{"date":"today","city":"hyderabad","fields":["tithi"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి 05:37 PM (21 Dec) వరకు. |
| ✓ | mix | code_mixed | Hyderabad లో sunrise ఎప్పుడు? | `{"date":"today","city":"hyderabad","fields":["sunrise"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో సూర్యోదయం 06:41 AM. |
| ✓ | mix | code_mixed | ee roju రాహుకాలం | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo rahukalam 04:23 PM - 05:46 PM. |
| ✓ | mix | code_mixed | Vizag లో రేపు nakshatram | `{"date":"tomorrow","city":"visakhapatnam","fields":["nakshatra"]}` | రేపు (21 Dec 2026, సోమవారం) విశాఖపట్నంలో నక్షత్రం: భరణి 01:09 PM వరకు, తర్వాత కృత్తిక 10:46 AM (22 Dec) వరకు. |
| ✓ | mix | code_mixed | repu good time ఏది? | `{"date":"tomorrow","city":"hyderabad","fields":["good_times"]}` | రేపు (21 Dec 2026, సోమవారం) హైదరాబాద్‌లో శుభ సమయాలు: ⏎ - బ్రహ్మ ముహూర్తం: 04:58 AM - 05:50 AM ⏎ - అమృత ఘడియలు: 08:42 AM - 10:11 AM ⏎ - అభిజిత్ ముహూర్తం: 11:5… |
| ✓ | mix | code_mixed | What is రాహుకాలం today? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | Today, 20 Dec 2026 (Sunday), Rahu Kalam in Hyderabad is 04:23 PM - 05:46 PM. |
| ✓ | mix | code_mixed | tomorrow tithi enti? | `{"date":"tomorrow","city":"hyderabad","fields":["tithi"]}` | repu (21 Dec 2026, Monday) Hyderabad lo tithi: Dwadashi 05:37 PM varaku, taruvata Trayodashi 02:24 PM (22 Dec) varaku. |
| ✓ | mix | code_mixed | ivala Vijayawada sunset time please | `{"date":"today","city":"vijayawada","fields":["sunset"]}` | Today, 20 Dec 2026 (Sunday), sunset in Vijayawada is at 05:40 PM. |
| ✓ | mix | code_mixed | Rahu kalam ivala yenni gantalaki? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo rahukalam 04:23 PM - 05:46 PM. |
| ✓ | mix | code_mixed | Today panchangam please | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad panchangam: ⏎ samvatsaram: Parabhava, masam: Margashira, Shukla Paksha ⏎ tithi: Ekadashi 08:15 PM varaku, taruvata Dw… |
| ✓ | mix | code_mixed | నేడు bad times ఏమిటి? | `{"date":"today","city":"hyderabad","fields":["bad_times"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో వర్జించవలసిన సమయాలు: ⏎ - వర్జ్యం: 11:06 AM - 12:38 PM ⏎ - యమగండం: 12:14 PM - 01:37 PM ⏎ - గుళిక కాలం: 03:00 PM - 04… |
| ✓ | tl | context | Repu nenu Vijayawada lo 10 gantalaki interview ki veltunna, aa time lo rahukalam undemo cheppandi | `{"date":"tomorrow","city":"vijayawada","fields":["rahu_kalam"]}` | repu (21 Dec 2026, Monday) Vijayawada lo rahukalam 07:54 AM - 09:18 AM. |
| ✓ | en | context | I have a flight tomorrow morning from Hyderabad, when is Rahu Kalam so I can avoid leaving then? | `{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}` | Tomorrow, 21 Dec 2026 (Monday), Rahu Kalam in Hyderabad is 08:04 AM - 09:28 AM. |
| ✓ | te | context | మా అమ్మాయి పుట్టినరోజు ఈరోజు, నక్షత్రం ఏదో తెలుసుకోవాలి | `{"date":"today","city":"hyderabad","fields":["nakshatra","nakshatra"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో నక్షత్రం: అశ్విని 02:56 PM వరకు, తర్వాత భరణి 01:09 PM (21 Dec) వరకు. |
| ✗ | tl | context | Ee roju kotha bandi konnam, pooja cheyyadaniki manchi time edi? | `{"date":"today","city":"hyderabad","fields":[" manchi samayalu","amrita_kalam"]}` | sorry andi, nenu panchangam prashnalaki matrame samadhanam ivvagalanu. |
| ✓ | en | context | We are planning a griha pravesham in Warangal the day after tomorrow, what are the good timings? | `{"date":"day_after_tomorrow","city":"warangal","fields":["good_times"]}` | The day after tomorrow, 22 Dec 2026 (Tuesday), auspicious times in Warangal: ⏎ - Brahma Muhurtham: 04:55 AM - 05:47 AM ⏎ - Amrita Kalam: 08:36 AM - 10:03 AM … |
| ✓ | te | context | నేను తిరుపతి వెళ్తున్నాను, అక్కడ రేపు సూర్యోదయం ఎన్ని గంటలకు? | `{"date":"tomorrow","city":"tirupati","fields":["sunrise"]}` | రేపు (21 Dec 2026, సోమవారం) తిరుపతిలో సూర్యోదయం 06:30 AM. |
| ✓ | tl | context | nanna garu adugutunnaru ivala e tithi ani | `{"date":"today","city":"hyderabad","fields":["tithi"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo tithi: Ekadashi 08:15 PM varaku, taruvata Dwadashi 05:37 PM (21 Dec) varaku. |
| ✗ | en | context | Before I start my morning prayers, when does Brahma Muhurtham start today? | `{"date":"today","city":"hyderabad","fields":["bad_times","gulika_kalam"]}` | Today, 20 Dec 2026 (Sunday), times to avoid in Hyderabad: ⏎ - Varjyam: 11:06 AM - 12:38 PM ⏎ - Yamagandam: 12:14 PM - 01:37 PM ⏎ - Gulika Kalam: 03:00 PM - 0… |
| ✓ | te | context | రేపు బ్యాంకులో పని ఉంది, వర్జ్యం ఎప్పుడో చెప్తే ఆ సమయం మానేస్తా | `{"date":"tomorrow","city":"visakhapatnam","fields":["varjyam","varjyam"]}` | రేపు (21 Dec 2026, సోమవారం) విశాఖపట్నంలో వర్జ్యం 11:57 PM - 01:24 AM (22 Dec). |
| ✓ | tl | context | Ma intlo ivala satyanarayana vratam, panchangam cheppandi | `{"date":"today","city":"hyderabad","fields":["summary","good_times"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad panchangam: ⏎ samvatsaram: Parabhava, masam: Margashira, Shukla Paksha ⏎ tithi: Ekadashi 08:15 PM varaku, taruvata Dw… |
| ✗ | tl | date_math | next sunday rahukalam? | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | Today, 20 Dec 2026 (Sunday), Rahu Kalam in Hyderabad is 04:23 PM - 05:46 PM. |
| ✗ | en | date_math | What's the tithi on Christmas? | `{"date":"today","city":"hyderabad","fields":["tithi"]}` | On 20 Dec 2026 (Sunday), the tithi in Hyderabad is Ekadashi until 08:15 PM, then Dwadashi until 05:37 PM (21 Dec). |
| ✗ | te | date_math | జనవరి 1న రాహుకాలం ఎప్పుడు? | `{"date":"2026-01-01","city":"hyderabad","fields":["rahu_kalam"]}` | 01 Jan 2026 (గురువారం) హైదరాబాద్‌లో రాహుకాలం 01:43 PM - 03:06 PM. |
| ✗ | te | date_math | 3 రోజుల తర్వాత నక్షత్రం ఏమిటి? | `{"date":"2026-05-03","city":"hyderabad","fields":["nakshatra"]}` | 03 May 2026 (ఆదివారం) హైదరాబాద్‌లో నక్షత్రం: విశాఖ 07:10 AM వరకు, తర్వాత అనూరాధ 09:58 AM (04 May) వరకు. |
| ✗ | tl | date_math | this saturday yamagandam eppudu? | `{"date":"today","city":"visakhapatnam","fields":["yamagandam"]}` | ee roju (20 Dec 2026, Sunday) Visakhapatnam lo yamagandam 11:55 AM - 01:18 PM. |
| ✗ | en | date_math | Sunrise on New Year's Day? | `{"date":"2026-09-02","city":"hyderabad","fields":["sunset"]}` | On 02 Sep 2026 (Wednesday), sunset in Hyderabad is at 06:29 PM. |
| ✗ | tl | date_math | vacche shukravaram tithi enti? | `{"date":"today","city":"visakhapatnam","fields":["tithi"]}` | ee roju (20 Dec 2026, Sunday) Visakhapatnam lo tithi: Ekadashi 08:15 PM varaku, taruvata Dwadashi 05:37 PM (21 Dec) varaku. |
| ✗ | tl | date_math | last friday nakshatram enti? | `{"date":"today","city":"hyderabad","fields":["nakshatra"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo nakshatram: Ashwini 02:56 PM varaku, taruvata Bharani 01:09 PM (21 Dec) varaku. |
| ✗ | tl | date_math | sankranti roju (jan 14) rahukalam | `{"date":"2026-01-14","city":"hyderabad","fields":["rahu_kalam"]}` | 14 Jan 2026 (Wednesday) Hyderabad lo rahukalam 12:25 PM - 01:49 PM. |
| ✗ | te | date_math | వచ్చే వారం ఇదే రోజు పంచాంగం | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్ పంచాంగం: ⏎ సంవత్సరం: పరాభవ, మాసం: మార్గశిరం, శుక్ల పక్షం ⏎ తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి ⏎ నక్షత్రం: అశ్వ… |
| ✓ | tl | unknown_city | Mumbai lo ivala rahukalam | `{"date":"today","city":"mumbai","fields":["rahu_kalam"]}` | sorry andi, mumbai ki naa daggara panchangam ledu. ee cities ki cheppagalanu: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal, Guntur, Nellore, Kurn… |
| ✓ | en | unknown_city | What is sunrise in Delhi tomorrow? | `{"date":"tomorrow","city":"delhi","fields":["sunrise"]}` | Sorry, I don't have Panchangam data for Delhi. I can answer for: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal, Guntur, Nellore, Kurnool, Rajahmun… |
| ✗ | tl | unknown_city | Ongole lo ivala rahukalam | `{"date":"today","city":"hyderabad","fields":["rahu_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo rahukalam 04:23 PM - 05:46 PM. |
| ✗ | te | unknown_city | నల్గొండలో రేపు యమగండం | `{"date":"tomorrow","city":"visakhapatnam","fields":["yamagandam"]}` | రేపు (21 Dec 2026, సోమవారం) విశాఖపట్నంలో యమగండం 10:32 AM - 11:55 AM. |
| ✗ | en | unknown_city | Rahu kaal in New York today | `{"date":"today","city":"visakhapatnam","fields":["rahu_kalam"]}` | Today, 20 Dec 2026 (Sunday), Rahu Kalam in Visakhapatnam is 04:04 PM - 05:27 PM. |
| ✗ | te | unknown_city | సిడ్నీలో ఈరోజు పంచాంగం | `{"date":"today","city":"hyderabad","fields":["summary"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్ పంచాంగం: ⏎ సంవత్సరం: పరాభవ, మాసం: మార్గశిరం, శుక్ల పక్షం ⏎ తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి ⏎ నక్షత్రం: అశ్వ… |
| ✗ | tl | unsupported | ugadi eppudu? | `{"date":"today","city":"hyderabad","fields":["good_times"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo manchi samayalu: ⏎ - Brahma Muhurtham: 04:57 AM - 05:49 AM ⏎ - Amrita Kalam: 08:03 AM - 09:35 AM ⏎ - Abhijit Muhur… |
| ✗ | en | unsupported | When is Diwali next year? | `{"date":"today","city":"hyderabad","fields":["samvatsara"]}` | Today, 20 Dec 2026 (Sunday), the Telugu year is Parabhava. |
| ✗ | te | unsupported | నా రాశి ఫలాలు ఈరోజు ఎలా ఉన్నాయి? | `{"date":"today","city":"hyderabad","fields":["yoga"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో యోగం: పరిఘ 08:10 AM వరకు, తర్వాత శివం 05:07 AM (21 Dec) వరకు. |
| ✗ | tl | unsupported | pelli ki manchi muhurtham next month lo edi? | `{"date":"today","city":"hyderabad","fields":["masa"]}` | ee roju (20 Dec 2026, Sunday) masam: Margashira. |
| ✓ | te | unsupported | తర్వాతి ఏకాదశి ఎప్పుడు వస్తుంది? | `{"date":"today","city":"hyderabad","fields":[" ఏకాదశి"]}` | క్షమించండి, నేను పంచాంగం ప్రశ్నలకు మాత్రమే సమాధానం ఇవ్వగలను. |
| ✗ | en | unsupported | Which nakshatra is good for naming a baby? | `{"date":"today","city":"hyderabad","fields":["good_times"]}` | Today, 20 Dec 2026 (Sunday), auspicious times in Hyderabad: ⏎ - Brahma Muhurtham: 04:57 AM - 05:49 AM ⏎ - Amrita Kalam: 08:03 AM - 09:35 AM ⏎ - Abhijit Muhur… |
| ✗ | tl | unsupported | amavasya eppudu? | `{"date":"today","city":"hyderabad","fields":["amrita_kalam"]}` | ee roju (20 Dec 2026, Sunday) Hyderabad lo amrutha ghadiyalu 08:03 AM - 09:35 AM. |
| ✗ | en | unsupported | Is today a good day to buy gold? | `{"date":"today","city":"guntur","fields":["good_times"]}` | Today, 20 Dec 2026 (Sunday), auspicious times in Guntur: ⏎ - Brahma Muhurtham: 04:48 AM - 05:39 AM ⏎ - Amrita Kalam: 08:03 AM - 09:35 AM ⏎ - Abhijit Muhurtha… |
| ✗ | te | unsupported | ఈ నెలలో మంచి రోజులు ఏవి? | `{"date":"today","city":"hyderabad","fields":["good_times"]}` | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో శుభ సమయాలు: ⏎ - బ్రహ్మ ముహూర్తం: 04:57 AM - 05:49 AM ⏎ - అమృత ఘడియలు: 08:03 AM - 09:35 AM ⏎ - అభిజిత్ ముహూర్తం: 11:… |
| ✗ | tl | unsupported | next month rahukalam list ivvu | `{"date":"today","city":"hyderabad","fields":["masa"]}` | ee roju (20 Dec 2026, Sunday) masam: Margashira. |
| ✓ | tl | chat | namaskaram andi | `-` | namaskaram! nenu Telugu panchangam assistant ni. tithi, nakshatram, rahukalam, manchi samayalu adagandi. |
| ✓ | en | chat | Good evening! | `-` | Hello! I am a Telugu Panchangam assistant. Ask me about tithi, nakshatra, Rahu Kalam or good times. |
| ✓ | te | chat | మీకు ధన్యవాదాలు | `-` | మీకు స్వాగతం! ఇంకేమైనా పంచాంగం వివరాలు కావాలంటే అడగండి. |
| ✓ | tl | chat | nuvvu em cheyagalavu? | `-` | nenu Telugu panchangam assistant ni. e date kaina, mee city ki tithi, nakshatram, rahukalam, manchi samayalu cheppagalanu. |
| ✗ | en | chat | Can you help me with my homework? | `{"date":"today","city":"hyderabad","fields":[" homీ"]}` | Sorry, I don't have Panchangam data for London. I can answer for: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal, Guntur, Nellore, Kurnool, Rajahmu… |
| ✗ | te | chat | ఈరోజు వార్తలు ఏమిటి? | `{"date":"today","city":"hyderabad","fields":[" వార్తలు"]}` | క్షమించండి, నిజామాబాద్ కోసం నా దగ్గర పంచాంగం లేదు. ఈ నగరాలకు చెప్పగలను: హైదరాబాద్, విజయవాడ, విశాఖపట్నం, తిరుపతి, వరంగల్, గుంటూరు, నెల్లూరు, కర్నూలు, రాజమహేంద… |
| ✗ | tl | chat | petrol rate entha ivala? | `{"date":"today","city":"visakhapatnam","fields":["bad_times"]}` | ee roju (20 Dec 2026, Sunday) Visakhapatnam lo varjinchavalasina samayalu: ⏎ - Varjyam: 11:06 AM - 12:38 PM ⏎ - Yamagandam: 11:55 AM - 01:18 PM ⏎ - Gulika Ka… |
| ✗ | en | chat | Write a poem about the moon | `{"date":"today","city":"hyderabad","fields":["durmuhurtham"]}` | Today, 20 Dec 2026 (Sunday), Durmuhurtham in Hyderabad is 04:18 PM - 05:02 PM. |
| ✓ | te | chat | బాగున్నారా? | `-` | క్షమించండి, నేను పంచాంగం ప్రశ్నలకు మాత్రమే సమాధానం ఇవ్వగలను. |
| ✓ | tl | chat | ok thanks bye | `-` | welcome andi! inka emaina panchangam details kaavalante adagandi. |
