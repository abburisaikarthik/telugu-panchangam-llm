# Telugu Panchangam LLM

A small Telugu language model, built from scratch, that answers Panchangam
(పంచాంగం) questions by calling an exact calculation engine.

| Stage | Status |
|---|---|
| 1. [Panchangam engine](#stage-1-panchangam-engine) (the tool) | done |
| 2. [Telugu corpus and tokenizer](#stage-2-telugu-corpus-and-tokenizer) | done |
| 3. [Pretrain a small Llama-style model](#stage-3-pretraining) (10M → 50M → 125M) | 10M done |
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

| Tokenizer | Vocab | Telugu | English | Tenglish text | Tenglish words | Panchangam |
|---|---:|---:|---:|---:|---:|---:|
| ours 8k | 8,192 | 2.25 | 2.22 | 3.14 | 4.09 | 4.86 |
| **ours 16k** | 16,384 | **2.01** | 1.95 | **2.68** | 3.63 | 4.64 |
| ours 32k | 32,768 | 1.82 | 1.74 | 2.28 | 3.22 | 4.53 |
| GPT-2 | 50,257 | 20.62 | 1.37 | 3.44 | 3.99 | 7.07 |
| GPT-4 | 100,277 | 13.29 | 1.39 | 3.22 | 3.73 | 5.93 |
| GPT-4o | 200,019 | 3.30 | 1.37 | 2.91 | 3.34 | 4.33 |

*Tenglish text* is romanized Telugu running text (Sangraha, held out);
*Tenglish words* are single words as people actually spell them (Aksharantar
test split, never used for training).

With a vocabulary 12 times smaller, ours needs 39% fewer tokens than GPT-4o
for Telugu, and 6.6 times fewer than GPT-4. For a model, fewer tokens per
sentence means more text fits in its context window and training is cheaper.

**Default: 16k.** The embedding table costs vocab × width parameters: at
width 768 that is 12.6M for 16k but 25.2M for 32k, a fifth of a 125M model,
for only 9% fewer Telugu tokens.

### Romanized Telugu (Tenglish)

People often type Telugu in Latin letters: "repu rahukalam entha?". The
first version had no such text and split it like English. Adding about 8%
Tenglish to the mix changed the 16k tokenizer like this:

| 16k tokenizer | Telugu | English | Tenglish text | Tenglish words |
|---|---:|---:|---:|---:|
| without Tenglish | 1.98 | 1.94 | 4.37 | 4.99 |
| with Tenglish | 2.01 | 1.95 | 2.68 | 3.63 |

39% fewer tokens for Tenglish text and 27% fewer for human-spelled words,
for 1.5% more on Telugu script. GPT-4o is still slightly better on single
human-spelled words (3.34), because people spell the same word many ways.

The Tenglish comes from three places:

* romanized Telugu running text from Sangraha (machine-transliterated);
* our own Telugu text romanized by [romanize.py](telugu_llm/data/romanize.py),
  which writes the way people type (no accents, `th`/`t`, `aa`/`a`, `v`/`w`
  variants) and often uses real human spellings from the Aksharantar word list.
  The romanizer produces the human spelling for 59% of unseen test words;
* Panchangam answers from our engine, rendered in Tenglish.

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
| [Telugu Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (Nov 2023) | CC-BY-SA-3.0 | 274M chars | 176M chars | 31% |
| [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha), Telugu, 1 of 41 files | CC-BY-4.0 | 356M chars | 341M chars | 44% |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC-BY-SA-3.0 | 267M chars | 213M chars | 14% |
| [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) synthetic, romanized Telugu, 1 of 64 files | CC-BY-4.0 | 306M chars | 299M chars | 4% |
| Sangraha Telugu romanized by `romanize.py` | CC-BY-4.0 | | | 3% |
| [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar), Telugu word pairs | CC-BY | 2.4M pairs | | spellings only |
| Panchangam text from our engine (Telugu, Tenglish, English, JSON) | this repo | | | 4% |

Cleaning removed 606k duplicate paragraphs from Telugu Wikipedia (mostly
templated village pages).

### Reproduce

```powershell
python -m telugu_llm.data.download --dry-run   # sizes (about 965 MB)
python -m telugu_llm.data.download
python -m telugu_llm.data.build_corpus clean   # ~4 min -> data/clean/
python -m telugu_llm.data.build_corpus mix     # ~2 min -> data/tokenizer/
python -m telugu_llm.tokenizer.train           # ~18 min for 8k+16k+32k
python -m telugu_llm.tokenizer.evaluate        # -> artifacts/tokenizer/report.md
```

```python
from telugu_llm.tokenizer import load_tokenizer

tok = load_tokenizer("artifacts/tokenizer/telugu-bpe-16k.json")
tok.encode("రేపు రాహుకాలం ఎప్పుడు?").tokens
```

## Stage 3: Pretraining

A Llama-style decoder written out in full in
[telugu_llm/model/model.py](telugu_llm/model/model.py): RMSNorm, rotary
position embeddings, SwiGLU, grouped-query attention, no biases, output layer
tied to the embedding. Three sizes, same code:

| Preset | Params | Shape | Context | Tokens (20 per param) | Time on RTX 4050 laptop |
|---|---:|---|---:|---:|---|
| tiny | 10.1M | dim 256, 8 layers, 8 heads (4 KV) | 512 | 202M | **46 min** (done) |
| small | ~44M | dim 512, 12 layers | 1024 | ~0.9B | overnight (estimate) |
| base | ~123M | dim 768, 16 layers | 1024 | ~2.5B | days; rent a GPU |

### Training data

The Stage 2 clean text, encoded with the 16k tokenizer (316M training tokens).
Each training sequence is drawn from one source with these probabilities:

| Source | Train tokens | Share of training |
|---|---:|---:|
| Telugu web text (Sangraha) | 87M | 46% |
| Telugu Wikipedia | 45M | 22% |
| Simple English Wikipedia | 72M | 15% |
| Romanized Telugu (Sangraha synthetic) | 90M | 6% |
| Telugu romanized by `romanize.py` | 14M | 6% |
| Panchangam text from the engine | 9M | 5% |

### How a step works

Random 512-token windows from the mix, 32 per step (16k tokens), bfloat16
mixed precision, AdamW (β 0.9/0.95, weight decay 0.1 on matrices only),
gradient clipping at 1.0, learning rate warmed up over 2% of steps to 2e-3,
then cosine decay to 10%. Every 500 steps: validation loss per source on
held-out text, sample continuations, checkpoint.

### Result: tiny (10M)

Validation loss (cross-entropy per token, lower is better) on held-out text.
An untrained model scores about 9.7 (ln 16384, a uniform guess):

| Source | Step 500 | Step 1,000 | Step 6,000 | Final (12,326) |
|---|---:|---:|---:|---:|
| Telugu web text | 5.83 | 5.31 | 4.46 | 4.13 |
| Telugu Wikipedia | 4.94 | 4.38 | 3.53 | 3.22 |
| English | 5.00 | 4.47 | 3.50 | 3.16 |
| Tenglish (Sangraha) | 5.28 | 4.60 | 3.64 | 3.30 |
| Tenglish (romanized) | 5.70 | 5.10 | 4.20 | 3.85 |
| Panchangam text | 1.03 | 0.80 | 0.43 | 0.33 |
| **Mix** | 5.23 | 4.70 | 3.84 | **3.53** |

Loss was still falling at the end, so a bigger model or more tokens will help.
The Panchangam text is very regular, so its loss is low: the model has
learned the format, not the astronomy (that is the engine's job).

Samples from the final model (temperature 0.8):

* **రేపు హైదరాబాద్‌లో** 2017లో జరిగిన తెలంగాణ జిల్లాల పునర్వ్యవస్థీకరణకు ముందు ఈ గ్రామం పాత నిజామాబాద్ జిల్లా లోని ఉప్పల్ మండలంలో ఉండేది…
* **ఈరోజు తిథి** ఏకాదశి సందర్భంగా శుక్రవారం ఉదయం 7 గంటలకు గణేషుడికి అభిషేకం చేసే అవకాశం లేదని…
* **ee roju** nundi taargallo okkokkaru. jantuvulu okkokka dhanyam undhi…
* **The capital of India**. The Treaty of Shilambur in the 2008 Indian Nassa Dwarg…

Fluent-sounding Telugu sentence structure, invented facts: that is what a
10M-parameter model learns from 200M tokens. It is a base model; it does
not follow instructions or answer questions yet (Stage 4).

The training log and settings are in [artifacts/pretrain/tiny/](artifacts/pretrain/tiny/).
Weights (`checkpoints/`, 38 MB) are not in Git.

### Reproduce

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,data,train]"
python -m telugu_llm.pretrain.prepare               # ~16 min -> data/pretrain/*.bin
python -m telugu_llm.pretrain.train --preset tiny   # ~46 min on an RTX 4050 laptop
python -m telugu_llm.pretrain.sample "ఈరోజు తిథి" -n 3
```

`--resume` continues from `checkpoints/<run>/last.pt`; `--max-steps 100`
is a quick smoke test.

## Project layout

```
panchangam/            Stage 1: the engine
  astro.py             Swiss Ephemeris wrappers: positions, sunrise, crossings
  core.py              tithi, nakshatra, yoga, karana, month, year
  muhurta.py           good and bad time windows
  names.py, cities.py  Telugu/English names, places
  __main__.py          command-line tool
telugu_llm/
  data/                Stage 2: sources, download, cleaning, corpus mix,
                       romanize.py (Telugu -> Tenglish)
  tokenizer/           Stage 2: tokenizer spec, training, evaluation
  model/               Stage 3: Llama-style transformer and size presets
  pretrain/            Stage 3: token files, data mix, training loop, sampling
artifacts/tokenizer/   trained tokenizers and report
artifacts/pretrain/    training logs and settings
tests/
  test_published.py    engine vs. a published panchangam
  test_invariants.py   engine properties that must always hold
  test_tokenizer.py    pre-tokenization, cleaning, trained tokenizer
  test_romanize.py     Telugu -> Tenglish rules
  test_model.py        model shapes, causality, RoPE, sizes, can it learn
data/                  downloaded and cleaned text (not in Git)
```
