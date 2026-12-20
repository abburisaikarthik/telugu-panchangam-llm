# Tool-use evaluation

Checkpoint `checkpoints/sft-small/best.pt`, 1000 held-out conversations, greedy decoding.

| Group | n | Tool call exact | Date | City | Fields | Faithful | Complete | Answer exact | Language | No call (chit-chat) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **all** | 1000 | 96.1% | 99.6% | 99.2% | 96.5% | 99.5% | 97.3% | 95.4% | 99.8% | 100.0% |
| seen | 500 | 99.4% | 100.0% | 99.6% | 99.8% | 99.2% | 98.1% | 97.0% | 100.0% | 100.0% |
| unseen | 500 | 93.0% | 99.2% | 98.8% | 93.4% | 99.8% | 96.6% | 93.8% | 99.6% | – |
| te | 351 | 97.4% | 100.0% | 100.0% | 97.4% | 100.0% | 96.5% | 96.6% | 100.0% | 100.0% |
| tl | 362 | 92.1% | 98.9% | 97.7% | 93.2% | 99.4% | 97.7% | 95.0% | 99.4% | 100.0% |
| en | 287 | 99.6% | 100.0% | 100.0% | 99.6% | 98.9% | 97.8% | 94.4% | 100.0% | 100.0% |
| bad_times | 46 | 100.0% | 100.0% | 100.0% | 100.0% | 89.1% | 76.1% | 63.0% | 95.7% | – |
| chat | 25 | – | – | – | – | – | – | 92.0% | 100.0% | 100.0% |
| clock | 59 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | – |
| good_times | 39 | 76.9% | 100.0% | 100.0% | 76.9% | 100.0% | 76.9% | 76.9% | 100.0% | – |
| multi_name | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | – |
| multi_time | 15 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 93.3% | 100.0% | – |
| name | 209 | 98.6% | 100.0% | 99.0% | 99.5% | 100.0% | 99.5% | 99.5% | 100.0% | – |
| summary | 107 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 98.1% | 96.3% | 100.0% | – |
| time | 422 | 94.8% | 99.3% | 99.1% | 95.0% | 100.0% | 99.3% | 97.9% | 100.0% | – |
| unknown_city | 27 | 88.9% | 96.3% | 96.3% | 88.9% | 100.0% | 100.0% | 100.0% | 100.0% | – |
| vara | 39 | 97.4% | 100.0% | 97.4% | 100.0% | 100.0% | 100.0% | 92.3% | 100.0% | – |

## Failures (first 25)

**en/bad_times/seen**: failed complete, answer_exact
- Q: `Which times should I avoid on 25th November for Warangal?`
- expected call: `{"date":"2026-11-25","city":"warangal","fields":["bad_times"]}`
- model call: `{"date":"2026-11-25","city":"warangal","fields":["bad_times"]}`
- expected: 'On 25 Nov 2026 (Wednesday), times to avoid in Warangal:\n- Yamagandam: 07:47 AM - 09:11 AM\n- Gulika Kalam: 10:35 AM - 11:58 AM\n- Durmuhurtham: 11:36 AM - 12:21 PM\n- Rahu Kalam: 11:58 AM - 01:22 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 AM (26 Nov) - 02:58 AM (26 Nov)'
- model: 'On 25 Nov 2026 (Wednesday), times to avoid in Warangal:\n- Yamagandam: 07:47 AM - 09:11 AM\n- Gulika Kalam: 10:35 AM - 11:58 AM\n- Durmuhurtham: 11:36 AM - 12:21 PM\n- Rahu Kalam: 11:58 AM - 01:22 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:33 PM - 02:58 PM\n- Varjyam: 01:3'

**en/bad_times/seen**: failed faithful, complete, answer_exact
- Q: `When should I not start anything on 28 January?`
- expected call: `{"date":"2028-01-28","city":"hyderabad","fields":["bad_times"]}`
- model call: `{"date":"2028-01-28","city":"hyderabad","fields":["bad_times"]}`
- expected: 'On 28 Jan 2028 (Friday), times to avoid in Hyderabad:\n- Gulika Kalam: 08:14 AM - 09:39 AM\n- Durmuhurtham: 09:05 AM - 09:50 AM\n- Rahu Kalam: 11:04 AM - 12:29 PM\n- Durmuhurtham: 12:52 PM - 01:37 PM\n- Yamagandam: 03:19 PM - 04:44 PM'
- model: 'On 28 Jan 2028 (Friday), times to avoid in Hyderabad:\n- Gulika Kalam: 08:14 AM - 09:39 AM\n- Durmuhurtham: 09:04 AM - 09:39 AM\n- Rahu Kalam: 11:04 AM - 12:29 PM\n- Durmuhurtham: 12:52 PM - 01:37 PM\n- Yamagandam: 03:19 PM - 04:44 PM'

**tl/chat/seen**: failed answer_exact
- Q: `bangaram dhara entha?`
- expected call: `(none)`
- model call: `None`
- expected: 'sorry andi, nenu panchangam prashnalaki matrame samadhanam ivvagalanu.'
- model: 'sorry andi, panchangam panchangam prashnalaki matrame samadhanam ivvagalanu.'

**en/multi_time/seen**: failed answer_exact
- Q: `Tell me Dur Muhurtham and Brahma Muhurat on June 12.`
- expected call: `{"date":"2018-06-12","city":"hyderabad","fields":["durmuhurtham","brahma_muhurtham"]}`
- model call: `{"date":"2018-06-12","city":"hyderabad","fields":["durmuhurtham","brahma_muhurtham"]}`
- expected: 'On 12 Jun 2018 (Tuesday), Durmuhurtham in Hyderabad is 08:19 AM - 09:12 AM and 11:11 PM - 11:54 PM.\nOn 12 Jun 2018 (Tuesday), Brahma Muhurtham in Hyderabad is 04:14 AM - 04:58 AM.'
- model: 'On 12 Jun 2018 (Tuesday), Durmuhurtham in Hyderabad is 08:19 AM - 09:12 AM and 11:11 PM - 11:54 PM.\nOn 11 Jun 2018 (Tuesday), Brahma Muhurtham in Hyderabad is 04:14 AM - 04:58 AM.'

**tl/name/seen**: failed city, call_exact
- Q: `thelugu samvatsaram ellundi enti?`
- expected call: `{"date":"day_after_tomorrow","city":"hyderabad","fields":["samvatsara"]}`
- model call: `{"date":"day_after_tomorrow","city":"tirupati","fields":["samvatsara"]}`
- expected: 'ellundi (17 Sep 2028, Sunday) samvatsaram: Kilaka.'
- model: 'ellundi (17 Sep 2028, Sunday) samvatsaram: Kilaka.'

**te/summary/seen**: failed complete, answer_exact
- Q: `చెన్నైలో ఈ రోజు పంచాంగం`
- expected call: `{"date":"today","city":"chennai","fields":["summary"]}`
- model call: `{"date":"today","city":"chennai","fields":["summary"]}`
- expected: 'ఈరోజు (21 Jan 2033, శుక్రవారం) చెన్నై పంచాంగం:\nసంవత్సరం: పరీధావి, మాసం: పుష్యం, కృష్ణ పక్షం\nతిథి: షష్ఠి 07:49 AM (22 Jan) వరకు\nనక్షత్రం: ఉత్తర 11:25 AM వరకు, తర్వాత హస్త\nసూర్యోదయం: 06:36 AM, సూర్యాస్తమయం: 06:05 PM\nరాహుకాలం: 10:54 AM - 12:20 PM'
- model: 'ఈరోజు (21 Jan 2033, శుక్రవారం) చెన్నై పంచాంగం:\nసంవత్సరం: పరీధావి, మాసం: పుష్యం, కృష్ణ పక్షం\nతిథి: షష్ఠి 07:49 AM (22 Jan) వరకు\nనక్షత్రం: ఉత్తర 11:25 AM వరకు, తర్వాత హస్త\nసూర్యోదయం: 06:05 PM, సూర్యాస్తమయం: 06:05 PM\nరాహుకాలం: 10:54 AM - 12:20 PM'

**tl/name/seen**: failed city, call_exact
- Q: `7 joolaina e paksham?`
- expected call: `{"date":"2022-07-07","city":"hyderabad","fields":["paksha"]}`
- model call: `{"date":"2022-07-07","city":"kurnool","fields":["paksha"]}`
- expected: '07 Jul 2022 (Thursday) paksham: Shukla Paksha.'
- model: '07 Jul 2022 (Thursday) paksham: Shukla Paksha.'

**tl/bad_times/seen**: failed faithful, complete, answer_exact
- Q: `ellundi e samayalu manchivi kaawu?`
- expected call: `{"date":"day_after_tomorrow","city":"hyderabad","fields":["bad_times"]}`
- model call: `{"date":"day_after_tomorrow","city":"hyderabad","fields":["bad_times"]}`
- expected: 'ellundi (05 Apr 2029, Thursday) Hyderabad lo varjinchavalasina samayalu:\n- Yamagandam: 06:08 AM - 07:40 AM\n- Varjyam: 07:47 AM - 09:22 AM\n- Gulika Kalam: 09:13 AM - 10:46 AM\n- Durmuhurtham: 10:15 AM - 11:05 AM\n- Rahu Kalam: 01:52 PM - 03:24 PM\n- Durmuhurtham: 03:12 PM - 04:02 PM\n- Varjyam: 07:13 PM - 08:52 PM'
- model: 'ellundi (05 Apr 2029, Thursday) Hyderabad lo varjinchavalasina samayalu:\n- Yamagandam: 06:08 AM - 07:40 AM\n- Varjyam: 07:47 AM - 09:22 AM\n- Gulika Kalam: 09:13 AM - 10:46 AM\n- Durmuhurtham: 10:13 AM - 11:05 AM\n- Rahu Kalam: 01:52 PM - 03:24 PM\n- Durmuhurtham: 03:12 PM - 04:02 PM\n- Varjyam: 07:13 PM - 08:52 PM'

**en/bad_times/seen**: failed faithful, complete, answer_exact
- Q: `When should I not start anything yesterday?`
- expected call: `{"date":"yesterday","city":"hyderabad","fields":["bad_times"]}`
- model call: `{"date":"yesterday","city":"hyderabad","fields":["bad_times"]}`
- expected: 'Yesterday, 28 Dec 2026 (Monday), times to avoid in Hyderabad:\n- Varjyam: 05:19 AM - 06:49 AM\n- Rahu Kalam: 08:08 AM - 09:31 AM\n- Yamagandam: 10:54 AM - 12:17 PM\n- Durmuhurtham: 12:40 PM - 01:24 PM\n- Gulika Kalam: 01:41 PM - 03:04 PM\n- Durmuhurtham: 02:53 PM - 03:37 PM\n- Varjyam: 12:17 AM (29 Dec) - 01:49 AM (29 Dec)'
- model: 'Yesterday, 28 Dec 2026 (Monday), times to avoid in Hyderabad:\n- Varjyam: 05:19 AM - 06:49 AM\n- Rahu Kalam: 08:08 AM - 09:31 AM\n- Yamagandam: 08:08 AM - 19:31 AM\n- Durmuhurtham: 12:40 PM - 01:24 PM\n- Gulika Kalam: 01:49 PM - 03:04 PM\n- Durmuhurtham: 02:53 PM - 03:37 PM\n- Varjyam: 12:17 AM (29 Dec) - 01:49 AM (29 Dec)'

**tl/chat/seen**: failed answer_exact
- Q: `bangaram dhara entha?`
- expected call: `(none)`
- model call: `None`
- expected: 'sorry andi, nenu panchangam prashnalaki matrame samadhanam ivvagalanu.'
- model: 'sorry andi, panchangam panchangam prashnalaki matrame samadhanam ivvagalanu.'

**te/good_times/seen**: failed fields, call_exact, complete, answer_exact
- Q: `5 మార్చిన శుభ సమయాలు ఏమిటి?`
- expected call: `{"date":"2020-03-05","city":"hyderabad","fields":["good_times"]}`
- model call: `{"date":"2020-03-05","city":"hyderabad","fields":["bad_times"]}`
- expected: '05 Mar 2020 (గురువారం) హైదరాబాద్\u200cలో శుభ సమయాలు:\n- బ్రహ్మ ముహూర్తం: 04:54 AM - 05:43 AM\n- అభిజిత్ ముహూర్తం: 12:04 PM - 12:51 PM'
- model: '05 Mar 2020 (గురువారం) హైదరాబాద్\u200cలో వర్జించవలసిన సమయాలు:\n- యమగండం: 06:31 AM - 08:01 AM\n- గుళిక కాలం: 09:30 AM - 10:59 AM\n- దుర్ముహూర్తం: 10:29 AM - 11:16 AM\n- రాహుకాలం: 01:57 PM - 03:26 PM\n- దుర్ముహూర్తం: 03:14 PM - 04:01 PM\n- వర్జ్యం: 11:02 PM - 12:35 AM (06 Mar)'

**en/bad_times/seen**: failed answer_exact
- Q: `what are the bad times today for rajamahendravaram?`
- expected call: `{"date":"today","city":"rajahmundry","fields":["bad_times"]}`
- model call: `{"date":"today","city":"rajahmundry","fields":["bad_times"]}`
- expected: 'Today, 12 Feb 2026 (Thursday), times to avoid in Rajahmundry:\n- Yamagandam: 06:30 AM - 07:57 AM\n- Gulika Kalam: 09:24 AM - 10:50 AM\n- Durmuhurtham: 10:21 AM - 11:08 AM\n- Rahu Kalam: 01:44 PM - 03:10 PM\n- Durmuhurtham: 02:59 PM - 03:45 PM\n- Varjyam: 10:33 PM - 12:19 AM (13 Feb)'
- model: 'Today, 12 Feb 2026 (Thursday), times in Rajahmundry:\n- Yamagandam: 06:30 AM - 07:57 AM\n- Gulika Kalam: 09:24 AM - 10:50 AM\n- Durmuhurtham: 10:21 AM - 11:08 AM\n- Rahu Kalam: 01:44 PM - 03:10 PM\n- Durmuhurtham: 02:59 PM - 03:45 PM\n- Varjyam: 10:33 PM - 12:19 AM (13 Feb)'

**en/summary/seen**: failed answer_exact
- Q: `Panchangam details on Jun 29 at Nellore please`
- expected call: `{"date":"2026-06-29","city":"nellore","fields":["summary"]}`
- model call: `{"date":"2026-06-29","city":"nellore","fields":["summary"]}`
- expected: 'On 29 Jun 2026 (Monday), panchangam for Nellore:\nYear: Parabhava, month: Jyeshtha, Shukla Paksha\nTithi: Pournami until 05:27 AM (30 Jun), then Padyami\nNakshatra: Moola until 04:04 AM (30 Jun), then Purvashadha\nSunrise: 05:44 AM, sunset: 06:43 PM\nRahu Kalam: 07:21 AM - 08:59 AM'
- model: 'On 29 Jun 2026 (Monday), panchangam for Nellore:\nYear: Parabhava, month: Jyeshtha, Shukla Paksha\nTithi: Pournami until 05:27 AM (30 Jun) varaku, taruvata Padyami\nNakshatra: Moola until 04:04 AM (30 Jun) varaku, taruvata Purvashadha\nsuryodayam: 05:44 AM, suryastamayam: 06:43 PM\nrahukalam: 07:21 AM - 08:59 AM'

**tl/bad_times/seen**: failed faithful, complete, answer_exact
- Q: `eeroju warangal lo chedu samayalu enti?`
- expected call: `{"date":"today","city":"warangal","fields":["bad_times"]}`
- model call: `{"date":"today","city":"warangal","fields":["bad_times"]}`
- expected: 'ee roju (13 Apr 2034, Thursday) Warangal lo varjinchavalasina samayalu:\n- Yamagandam: 05:57 AM - 07:31 AM\n- Varjyam: 07:01 AM - 08:38 AM\n- Gulika Kalam: 09:05 AM - 10:38 AM\n- Durmuhurtham: 10:07 AM - 10:57 AM\n- Rahu Kalam: 01:46 PM - 03:20 PM\n- Durmuhurtham: 03:08 PM - 03:58 PM'
- model: 'ee roju (13 Apr 2034, Thursday) Warangal lo varjinchavalasina samayalu:\n- Yamagandam: 05:57 AM - 07:31 AM\n- Varjyam: 07:01 AM - 08:38 AM\n- Gulika Kalam: 09:05 AM - 10:38 AM\n- Durmuhurtham: 10:05 AM - 10:57 AM\n- Rahu Kalam: 01:46 PM - 03:20 PM\n- Durmuhurtham: 03:08 PM - 03:58 PM'

**en/bad_times/seen**: failed answer_exact
- Q: `list the inauspicious timings today at kakinada.`
- expected call: `{"date":"today","city":"kakinada","fields":["bad_times"]}`
- model call: `{"date":"today","city":"kakinada","fields":["bad_times"]}`
- expected: 'Today, 25 Jul 2029 (Wednesday), times to avoid in Kakinada:\n- Varjyam: 05:35 AM - 07:11 AM\n- Yamagandam: 07:16 AM - 08:53 AM\n- Gulika Kalam: 10:30 AM - 12:07 PM\n- Durmuhurtham: 11:42 AM - 12:33 PM\n- Rahu Kalam: 12:07 PM - 01:45 PM\n- Varjyam: 01:41 AM (26 Jul) - 03:19 AM (26 Jul)'
- model: 'Today, 25 Jul 2029 (Wednesday), times in Kakinada:\n- Varjyam: 05:35 AM - 07:11 AM\n- Yamagandam: 07:16 AM - 08:53 AM\n- Gulika Kalam: 10:30 AM - 12:07 PM\n- Durmuhurtham: 11:42 AM - 12:33 PM\n- Rahu Kalam: 12:07 PM - 01:45 PM\n- Varjyam: 01:41 AM (26 Jul) - 03:19 AM (26 Jul)'

**tl/bad_times/seen**: failed complete, answer_exact
- Q: `30 october roju e time manchidi kaadu?`
- expected call: `{"date":"2027-10-30","city":"hyderabad","fields":["bad_times"]}`
- model call: `{"date":"2027-10-30","city":"hyderabad","fields":["bad_times"]}`
- expected: '30 Oct 2027 (Saturday) Hyderabad lo varjinchavalasina samayalu:\n- Gulika Kalam: 06:14 AM - 07:40 AM\n- Durmuhurtham: 06:14 AM - 07:00 AM\n- Durmuhurtham: 07:00 AM - 07:46 AM\n- Rahu Kalam: 09:07 AM - 10:33 AM\n- Yamagandam: 01:26 PM - 02:53 PM\n- Varjyam: 03:17 PM - 04:52 PM'
- model: '30 Oct 2027 (Saturday) Hyderabad lo varjinchavalasina samayalu:\n- Gulika Kalam: 06:14 AM - 07:40 AM\n- Durmuhurtham: 06:14 AM - 07:00 AM\n- Durmuhurtham: 07:00 AM - 07:46 AM\n- Rahu Kalam: 09:07 AM - 10:33 AM\n- Yamagandam: 09:07 AM - 10:33 AM\n- Varjyam: 03:17 PM - 04:52 PM'

**tl/summary/seen**: failed complete, answer_exact
- Q: `iroju vijayavadalo panchangam cheppandi`
- expected call: `{"date":"today","city":"vijayawada","fields":["summary"]}`
- model call: `{"date":"today","city":"vijayawada","fields":["summary"]}`
- expected: 'ee roju (20 Dec 2019, Friday) Vijayawada panchangam:\nsamvatsaram: Vikari, masam: Margashira, Krishna Paksha\ntithi: Navami 07:17 PM varaku, taruvata Dashami\nnakshatram: Hasta 09:09 PM varaku, taruvata Chitta\nsuryodayam: 06:30 AM, suryastamayam: 05:39 PM\nrahukalam: 10:41 AM - 12:05 PM'
- model: 'ee roju (20 Dec 2019, Friday) Vikari, Vikari, manchi samayalu:\n- Vikari, masam: Margashira, Krishna Paksha\n- Krishna Paksha\n- Navami\n- Navami\n- Navami\n- Navami\n- Dashami\n- Dashami\n- Krishna Paksha\n- Navami\n- Navami\n- Navami\n- Navami\n- Dashami\n- Dashami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Dashami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Navami\n- Nav'

**en/vara/unseen**: failed answer_exact
- Q: `which day of the week falls on 11 april?`
- expected call: `{"date":"2033-04-11","city":"hyderabad","fields":["vara"]}`
- model call: `{"date":"2033-04-11","city":"hyderabad","fields":["vara"]}`
- expected: '11 Apr 2033 is a Monday.'
- model: 'On 11 Apr 2033 is a Monday.'

**te/good_times/unseen**: failed fields, call_exact, complete, answer_exact
- Q: `24-12-2027 న ఏ సమయం మంచిది నెల్లూరులో?`
- expected call: `{"date":"2027-12-24","city":"nellore","fields":["good_times"]}`
- model call: `{"date":"2027-12-24","city":"nellore","fields":["rahu_kalam"]}`
- expected: '24 Dec 2027 (శుక్రవారం) నెల్లూరులో శుభ సమయాలు:\n- బ్రహ్మ ముహూర్తం: 04:49 AM - 05:40 AM\n- అభిజిత్ ముహూర్తం: 11:47 AM - 12:32 PM\n- అమృత ఘడియలు: 03:50 PM - 05:29 PM'
- model: '24 Dec 2027 (శుక్రవారం) నెల్లూరులో రాహుకాలం 10:45 AM - 12:09 PM.'

**tl/time/unseen**: failed fields, call_exact
- Q: `november 18 kakinada gulika kaalam eppudu andi?`
- expected call: `{"date":"2018-11-18","city":"kakinada","fields":["gulika_kalam"]}`
- model call: `{"date":"2018-11-18","city":"kakinada","fields":["gulika_kalam","gulika_kalam"]}`
- expected: '18 Nov 2018 (Sunday) Kakinada lo gulika kalam 02:36 PM - 04:01 PM.'
- model: '18 Nov 2018 (Sunday) Kakinada lo gulika kalam 02:36 PM - 04:01 PM.'

**tl/time/unseen**: failed fields, call_exact, answer_exact
- Q: `yesterday rajahmundry lo yamaganda kaalam eppudu andi?`
- expected call: `{"date":"yesterday","city":"rajahmundry","fields":["yamagandam"]}`
- model call: `{"date":"yesterday","city":"rajahmundry","fields":["yamagandam","durmuhurtham"]}`
- expected: 'ninna (22 Apr 2031, Tuesday) Rajahmundry lo yamagandam 08:52 AM - 10:27 AM.'
- model: 'ninna (22 Apr 2031, Tuesday) Rajahmundry lo yamagandam 08:52 AM - 10:27 AM.\nninna (22 Apr 2031, Tuesday) Rajahmundry lo durmuhurtham 08:14 AM - 09:05 AM mariyu 10:53 PM - 11:38 PM.'

**tl/bad_times/unseen**: failed complete, answer_exact
- Q: `reepu ashubha samayalu`
- expected call: `{"date":"tomorrow","city":"hyderabad","fields":["bad_times"]}`
- model call: `{"date":"tomorrow","city":"hyderabad","fields":["bad_times"]}`
- expected: 'repu (01 Mar 2028, Wednesday) Hyderabad lo varjinchavalasina samayalu:\n- Yamagandam: 08:03 AM - 09:31 AM\n- Gulika Kalam: 11:00 AM - 12:28 PM\n- Durmuhurtham: 12:05 PM - 12:52 PM\n- Rahu Kalam: 12:28 PM - 01:57 PM\n- Varjyam: 01:34 PM - 03:18 PM\n- Varjyam: 04:04 AM (02 Mar) - 05:45 AM (02 Mar)'
- model: 'repu (01 Mar 2028, Wednesday) Hyderabad lo varjinchavalasina samayalu:\n- Yamagandam: 08:03 AM - 09:31 AM\n- Gulika Kalam: 11:00 AM - 12:28 PM\n- Durmuhurtham: 12:05 PM - 12:52 PM\n- Rahu Kalam: 12:28 PM - 01:57 PM\n- Varjyam: 04:04 AM (02 Mar) - 05:45 AM (02 Mar)'

**tl/unknown_city/unseen**: failed fields, call_exact
- Q: `jul 15 nizamabad lo brahma muhurtam eppudu andi?`
- expected call: `{"date":"2032-07-15","city":"nizamabad","fields":["brahma_muhurtham"]}`
- model call: `{"date":"2032-07-15","city":"nizamabad","fields":["brahma_muhurtham","brahma_muhurtham"]}`
- expected: 'sorry andi, nizamabad ki naa daggara panchangam ledu. ee cities ki cheppagalanu: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal, Guntur, Nellore, Kurnool, Rajahmundry, Kakinada, Karimnagar, Khammam, Anantapur, Chennai, Bengaluru.'
- model: 'sorry andi, nizamabad ki naa daggara panchangam ledu. ee cities ki cheppagalanu: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal, Guntur, Nellore, Kurnool, Rajahmundry, Kakinada, Karimnagar, Khammam, Anantapur, Chennai, Bengaluru.'

**te/good_times/unseen**: failed fields, call_exact, complete, answer_exact
- Q: `రేపు ఏ సమయం మంచిది?`
- expected call: `{"date":"tomorrow","city":"hyderabad","fields":["good_times"]}`
- model call: `{"date":"tomorrow","city":"hyderabad","fields":["bad_times"]}`
- expected: 'రేపు (23 Sep 2026, బుధవారం) హైదరాబాద్\u200cలో శుభ సమయాలు:\n- బ్రహ్మ ముహూర్తం: 04:30 AM - 05:18 AM\n- అమృత ఘడియలు: 11:34 PM - 01:16 AM (24 Sep)'
- model: 'రేపు (23 Sep 2026, బుధవారం) హైదరాబాద్\u200cలో వర్జించవలసిన సమయాలు:\n- యమగండం: 07:36 AM - 09:07 AM\n- గుళిక కాలం: 10:38 AM - 12:08 PM\n- దుర్ముహూర్తం: 11:44 AM - 12:33 PM\n- రాహుకాలం: 12:08 PM - 01:39 PM\n- వర్జ్యం: 01:24 PM - 03:05 PM'

**tl/time/unseen**: failed fields, call_exact, answer_exact
- Q: `tomorrow rahukalam eppudu andi?`
- expected call: `{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}`
- model call: `{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam","gulika_kalam"]}`
- expected: 'repu (14 Apr 2026, Tuesday) Hyderabad lo rahukalam 03:24 PM - 04:58 PM.'
- model: 'repu (14 Apr 2026, Tuesday) Hyderabad lo rahukalam 03:24 PM - 04:58 PM.\nrepu (14 Apr 2026, Tuesday) Hyderabad lo gulika kalam 12:16 PM - 01:50 PM.'

