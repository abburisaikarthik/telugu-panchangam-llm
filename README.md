# Telugu Panchangam LLM

A small Telugu language model, built from scratch, that answers Panchangam
(పంచాంగం) questions by calling an exact calculation engine.

| Stage | Status |
|---|---|
| 1. [Panchangam engine](#stage-1-panchangam-engine) (the tool) | done |
| 2. [Telugu corpus and tokenizer](#stage-2-telugu-corpus-and-tokenizer) | done |
| 3. Pretrain a small Llama-style Telugu model (10M → 50M → 125M) | next |
| 4. Tool-use training data generated from the engine | |
| 5. Evaluation: tool-call accuracy, faithfulness, Telugu fluency | |
| 6. Serve: API, chat UI, GGUF build for Ollama | |

## Stage 1: Panchangam engine

Exact, location-aware Telugu Panchangam calculations: the **tool layer**
for the model.

A language model cannot compute where the Sun and Moon are, so it should
never guess a tithi or a Rahu Kalam. Instead the model calls this engine
and turns its output into a natural Telugu answer:

```
User:   రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?
Model:  calls compute_panchangam(date=tomorrow, place="hyderabad")
Engine: {"timings": [{"key": "rahu_kalam", "start": "...", ...}], ...}
Model:  రేపు రాహుకాలం ఉదయం 9:27 నుండి 10:50 వరకు.
```

### What it calculates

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

### Accuracy

`tests/test_published.py` compares the engine with Drik Panchang
(Hyderabad) on 29 days: four full days plus Durmuhurtham, Varjyam and Amrita
Kalam windows for all 27 nakshatras and all 7 weekdays. Everything agrees
within 2 minutes, which is the usual spread between published panchangams.
Revati's Varjyam start is the one table value not yet cross-checked.

### Usage

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,data]"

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

## Stage 2: Telugu corpus and tokenizer

A byte-level BPE tokenizer (the GPT-4 / Llama 3 family) trained on our own
Telugu-heavy corpus. The trained files are in
[artifacts/tokenizer/](artifacts/tokenizer/); the full comparison is in
[report.md](artifacts/tokenizer/report.md).

### Results

Tokens per word on held-out text, which no tokenizer was trained on
(lower is better):

| Tokenizer | Vocab | Telugu | English | Panchangam |
|---|---:|---:|---:|---:|
| ours 8k | 8,192 | 2.22 | 2.22 | 4.84 |
| **ours 16k** | 16,384 | **1.98** | 1.94 | 4.63 |
| ours 32k | 32,768 | 1.80 | 1.72 | 4.51 |
| GPT-2 | 50,257 | 20.62 | 1.37 | 7.07 |
| GPT-4 | 100,277 | 13.29 | 1.39 | 5.93 |
| GPT-4o | 200,019 | 3.30 | 1.37 | 4.33 |

With a vocabulary 12 times smaller, ours needs 40% fewer tokens than GPT-4o
for Telugu, and 6.7 times fewer than GPT-4. For a model, fewer tokens per
sentence means more text fits in its context window and training is cheaper.

**Default: 16k.** The embedding table costs vocab × width parameters: at
width 768 that is 12.6M for 16k but 25.2M for 32k, a fifth of a 125M model,
for only 9% fewer Telugu tokens.

### Design choices

* **Telugu words stay whole.** GPT-2's pre-tokenizer keeps `\p{L}` (letters)
  together, but Telugu vowel signs and the virama are `\p{M}` (marks), so it
  cuts రాహుకాలం into 8 pieces. Ours keeps letters, marks and the zero-width
  joiners together.
* **Digits one at a time**, so the model copies times like 09:27 exactly.
* **Every byte is in the vocabulary**, so any text encodes: no `<unk>`.
* **16 special tokens with fixed ids** for chat and tool calls
  (`<|user|>`, `<|tool_call|>`, `<|tool_result|>`, ...), 7 of them reserved.
* **Same cleaning for tokenizer and model**: NFC normalization, junk
  characters removed, short and wrong-script paragraphs dropped, duplicate
  paragraphs removed (including copies that differ only in numbers).

### Data

| Source | License | Raw | After cleaning | In tokenizer mix |
|---|---|---:|---:|---:|
| [Telugu Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (Nov 2023) | CC-BY-SA-3.0 | 274M chars | 176M chars | 34% |
| [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha), Telugu, 1 of 41 files | CC-BY-4.0 | 356M chars | 341M chars | 48% |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC-BY-SA-3.0 | 267M chars | 213M chars | 15% |
| Panchangam text from our engine | this repo | | | 3% |

Cleaning removed 606k duplicate paragraphs from Telugu Wikipedia (mostly
templated village pages).

### Reproduce

```powershell
python -m telugu_llm.data.download --dry-run   # sizes (about 710 MB)
python -m telugu_llm.data.download
python -m telugu_llm.data.build_corpus clean   # ~3 min -> data/clean/
python -m telugu_llm.data.build_corpus mix     # ~1 min -> data/tokenizer/
python -m telugu_llm.tokenizer.train           # ~13 min for 8k+16k+32k
python -m telugu_llm.tokenizer.evaluate        # -> artifacts/tokenizer/report.md
```

```python
from telugu_llm.tokenizer import load_tokenizer

tok = load_tokenizer("artifacts/tokenizer/telugu-bpe-16k.json")
tok.encode("రేపు రాహుకాలం ఎప్పుడు?").tokens
```

### Known gap

Romanized Telugu ("repu rahukalam entha?") is tokenized like English
because there is no romanized Telugu in the corpus. If Tenglish questions
matter, add romanized text to the mix before Stage 3, since the tokenizer
cannot change after pretraining starts.

## Project layout

```
panchangam/            Stage 1: the engine
  astro.py             Swiss Ephemeris wrappers: positions, sunrise, crossings
  core.py              tithi, nakshatra, yoga, karana, month, year
  muhurta.py           good and bad time windows
  names.py, cities.py  Telugu/English names, places
  __main__.py          command-line tool
telugu_llm/
  data/                Stage 2: sources, download, cleaning, corpus mix
  tokenizer/           Stage 2: tokenizer spec, training, evaluation
artifacts/tokenizer/   trained tokenizers and report
tests/
  test_published.py    engine vs. a published panchangam
  test_invariants.py   engine properties that must always hold
  test_tokenizer.py    pre-tokenization, cleaning, trained tokenizer
data/                  downloaded and cleaned text (not in Git)
```
