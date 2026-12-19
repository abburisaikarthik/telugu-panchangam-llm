# Telugu Panchangam Engine

Exact, location-aware Telugu Panchangam (పంచాంగం) calculations: the
**tool layer** for a small Telugu language model.

A language model cannot compute where the Sun and Moon are, so it should
never guess a tithi or a Rahu Kalam. Instead the model calls this engine
and turns its output into a natural Telugu answer:

```
User:   రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?
Model:  calls compute_panchangam(date=tomorrow, place="hyderabad")
Engine: {"timings": [{"key": "rahu_kalam", "start": "...", ...}], ...}
Model:  రేపు రాహుకాలం ఉదయం 9:27 నుండి 10:50 వరకు.
```

## What it calculates

| Element | How |
|---|---|
| Sunrise, sunset | Swiss Ephemeris, upper limb + refraction, at the place |
| Tithi, paksha | Moon − Sun elongation, 12° per tithi |
| Nakshatra | Sidereal Moon (Lahiri ayanamsa), 13°20′ each |
| Yoga | Sidereal Sun + Moon, 13°20′ each |
| Karana | Half tithi (6°), 60 per lunar month |
| Masa (month), adhika masa | Amanta: named from the Sun's sign at the opening new moon |
| Samvatsara (60-year name) | Changes on Ugadi, computed from the Padyami tithi |
| Ritu, ayana, vara, Sun/Moon rashi | Standard rules |
| Rahu Kalam, Yamagandam, Gulika | Daytime split into 8 parts, by weekday |
| Durmuhurtham, Abhijit, Brahma Muhurtham | Day/night split into 15 muhurtams |
| Varjyam, Amrita Kalam | Fixed ghati per nakshatra, 4 ghatis long |

Every element is returned with **start and end times** for the whole Hindu
day (sunrise to next sunrise), with English and Telugu names.

## Accuracy

`tests/test_published.py` compares the engine with Drik Panchang
(Hyderabad) on 29 days: four full days plus Durmuhurtham, Varjyam and Amrita
Kalam windows for all 27 nakshatras and all 7 weekdays. Everything agrees
within 2 minutes, which is the usual spread between published panchangams.
Revati's Varjyam start is the one table value not yet cross-checked.

## Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m panchangam                                  # today, Hyderabad, Telugu
python -m panchangam --date 2026-12-19 --lang en
python -m panchangam --city vijayawada
python -m panchangam --lat 18.10 --lon 83.40           # any place
python -m panchangam --json                           # tool output for the model
pytest
```

```python
from datetime import date
from panchangam import compute_panchangam

p = compute_panchangam(date(2026, 12, 19), "hyderabad")
p.tithi[0].name_te       # 'దశమి'
p.to_dict()              # JSON-ready dict
```

Built-in cities: Hyderabad, Vijayawada, Visakhapatnam, Tirupati, Warangal,
Guntur, Nellore, Kurnool, Rajahmundry, Kakinada, Karimnagar, Khammam,
Anantapur, Chennai, Bengaluru (`panchangam/cities.py`).

## Project layout

```
panchangam/
  astro.py     Swiss Ephemeris wrappers: positions, sunrise, crossing finder
  core.py      tithi, nakshatra, yoga, karana, month, year -> Panchangam
  muhurta.py   good and bad time windows
  names.py     English and Telugu names
  cities.py    places
  __main__.py  command-line tool
tests/
  test_published.py   vs. a published panchangam
  test_invariants.py  properties that must always hold
```

## Roadmap (the Telugu LLM)

1. **Panchangam engine** (this repo, done)
2. Telugu text corpus and a custom BPE tokenizer
3. Pretrain a small Llama-style Telugu model from scratch (10M → 50M → 125M)
4. Synthetic tool-use training data generated from this engine
   (Telugu, English and Tenglish questions)
5. Evaluation: tool-call accuracy, answer faithfulness, Telugu fluency
6. Serve: API, chat UI, GGUF build for Ollama
