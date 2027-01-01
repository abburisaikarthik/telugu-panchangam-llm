# Telugu Panchangam LLM

A small Telugu language model, built from scratch, that answers Panchangam
(పంచాంగం) questions by calling an exact calculation engine.

**Download the model:** [saikarthikabburi/telugu-panchangam-44m](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m)
on Hugging Face (84 MB, loads with `transformers`). The pretrained base model,
before fine-tuning, is [saikarthikabburi/telugu-44m-base](https://huggingface.co/saikarthikabburi/telugu-44m-base).
The 125M model, pretrained on 6B tokens on a rented GPU, answers more questions right (89% vs 82%):
[saikarthikabburi/telugu-panchangam-125m](https://huggingface.co/saikarthikabburi/telugu-panchangam-125m)
(245 MB, [Stage 7](#result-the-125m-model)); its base model is
[saikarthikabburi/telugu-125m-base](https://huggingface.co/saikarthikabburi/telugu-125m-base).
Google's Gemma 4 E2B fine-tuned on the same conversations answers more questions right
(92% vs 82%): [saikarthikabburi/telugu-panchangam-gemma4-e2b](https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b)
(5.8 GB, [Stage 8](#stage-8-fine-tuning-a-pretrained-model-gemma-4-e2b)).
The trimmed Gemma it was fine-tuned from, text only with a Telugu and English vocabulary, is
[saikarthikabburi/gemma-4-e2b-te-trimmed](https://huggingface.co/saikarthikabburi/gemma-4-e2b-te-trimmed).
The three fine-tuned models are in the collection [Telugu Panchangam LLM](https://huggingface.co/collections/saikarthikabburi/telugu-panchangam-llm-6b31c3313fa75cdc133de217),
and the three base models in [Telugu base models](https://huggingface.co/collections/saikarthikabburi/telugu-base-models-6b37b561d617dd42feeab4cc).
The 145 hand-written test questions are published as a benchmark that any model can be scored on:
[saikarthikabburi/telugu-panchangam-benchmark](https://huggingface.co/datasets/saikarthikabburi/telugu-panchangam-benchmark)
([below](#the-published-benchmark)).

![The chat page answering a question in Telugu, one in Tenglish and one in English, with the engine call under each answer](docs/chat-screenshot.jpg)

| Stage | Status |
|---|---|
| 1. [Panchangam engine](#stage-1-panchangam-engine) (the tool) | done |
| 2. [Telugu corpus and tokenizer](#stage-2-telugu-corpus-and-tokenizer) | done |
| 3. [Pretrain a small Llama-style model](#stage-3-pretraining) (10M → 50M → 125M) | 10M, 44M, 125M done |
| 4. [Teach it to call the engine](#stage-4-tool-use) (fine-tuning on generated conversations) | done (44M, 125M) |
| 5. [Evaluation](#stage-5-evaluation): hand-written questions, baselines, fluency, speed | done |
| 6. [Serving](#stage-6-serving): HTTP API, streaming chat page, release bundle | done |
| 7. [The 125M model on a rented GPU](#stage-7-the-125m-model-on-a-rented-gpu), round-3 fine-tuning data | done: 89% vs 82% correct, $45 |
| 8. [Fine-tuning a pretrained model](#stage-8-fine-tuning-a-pretrained-model-gemma-4-e2b) (Gemma 4 E2B, trimmed vocabulary, QLoRA) | done: 92% vs 82% correct |

## Model architecture

A decoder-only transformer in the style of Llama, written from scratch in
[model.py](telugu_llm/model/model.py) (about 230 lines of PyTorch). It reads
tokens and predicts the next one, and it can only look back at earlier tokens.
Chat and tool calls are the same next-token prediction over a text format
(see [Stage 4](#conversation-format)).

```mermaid
flowchart TB
    IN["Tokens<br/>(16,384-token Telugu / English / Tenglish vocabulary)"] --> EMB["Token embedding<br/>16,384 x 512"]
    EMB --> B
    subgraph B["Transformer block, repeated 12 times"]
        direction TB
        N1["RMSNorm"] --> ATT["Causal self-attention<br/>8 query heads, 4 key/value heads (GQA)<br/>RoPE on queries and keys"]
        ATT --> R1(("+"))
        R1 --> N2["RMSNorm"] --> FFN["SwiGLU feed-forward<br/>512 -> 1408 -> 512"]
        FFN --> R2(("+"))
    end
    B --> NF["Final RMSNorm"]
    NF --> OUT["Output layer<br/>shares weights with the embedding"]
    OUT --> P["Scores for each of the 16,384 possible next tokens"]
```

Each `+` is a residual connection: the block's input is added back to its
output, so every block makes a small change to a running "stream" rather than
replacing it.

### The 44M model in numbers

| | |
|---|---|
| Layers | 12 |
| Width (`dim`) | 512 |
| Attention heads | 8 query heads of size 64; 4 key/value heads |
| Feed-forward width | 1,408 (SwiGLU) |
| Vocabulary | 16,384 tokens |
| Context | 1,024 tokens |
| Parameters | 43,790,848 |
| Weights on disk | 167 MB in float32, 84 MB in float16 (the release) |

Where the parameters are:

| Part | Parameters | Share |
|---|---:|---:|
| Token embedding (also the output layer) | 8,388,608 | 19% |
| Attention, 12 layers × 786,432 | 9,437,184 | 22% |
| Feed-forward, 12 layers × 2,162,688 | 25,952,256 | 59% |
| Norms | 12,800 | 0.03% |

The same code builds all three sizes in [config.py](telugu_llm/model/config.py)
(tiny 10M, small 44M, base 123M), only wider and deeper.

### The parts, and why each one

* **RMSNorm** before attention and before the feed-forward ("pre-norm").
  Each vector is scaled to a steady size so that training stays stable as
  layers stack up. It is simpler than the original LayerNorm (no mean, no
  bias) and works as well. It is computed in float32 even when the rest runs
  in bfloat16.
* **Rotary position embeddings (RoPE).** Attention by itself does not know
  word order. RoPE rotates each query and key vector by an angle that grows
  with its position, so the match between two tokens depends on how far apart
  they are. There are no position weights to learn.
* **Causal self-attention.** Each token gathers information from the tokens
  before it, never after (the causal mask). This is what lets the model
  generate text left to right, and the test suite checks that changing a
  later token never changes an earlier prediction.
* **Grouped-query attention (GQA).** 8 heads ask questions (queries), but
  only 4 sets of keys and values answer them, each shared by 2 heads. That
  halves the memory for keys and values, which matters when generating.
* **SwiGLU feed-forward.** Where most of the parameters, and most of what the
  model "knows", sit. Two projections up to 1,408; one passes through the
  SiLU function and acts as a gate on the other; a third projects back to
  512: `w2(silu(w1 x) * w3 x)`.
* **Tied embeddings.** The table that turns a token into a vector is also
  used, in reverse, to turn the final vector into scores for every token. It
  saves 8.4M parameters (16% of the model), which matters at this size.
* **No bias terms** anywhere, as in Llama: they add parameters without
  helping.
* **Initialisation:** weights start small and random (standard deviation
  0.02). The two layers that write into the residual stream start smaller
  still (divided by √(2 × layers)), so the stream does not grow with depth.

### Generating text

[`Transformer.stream`](telugu_llm/model/model.py) produces one token at a
time with a **KV cache**. The prompt is processed once, and the keys and
values of every layer are kept. Each new token then needs only one position
of work instead of re-reading the whole conversation. For this model the
cache holds 24 KB per token (12 layers × 4 key/value heads × 64 × 2, in
float32). GQA is why that is not 48 KB. Sampling is greedy (temperature 0) in
the assistant, so the same question always gets the same answer.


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
[telugu_llm/model/model.py](telugu_llm/model/model.py) (see
[Model architecture](#model-architecture)). Three sizes, same code:

| Preset | Params | Shape | Context | Tokens (20 per param) | Time on RTX 4050 laptop |
|---|---:|---|---:|---:|---|
| tiny | 10.1M | dim 256, 8 layers, 8 heads (4 KV) | 512 | 202M | **46 min** (done) |
| small | 43.8M | dim 512, 12 layers, 8 heads (4 KV) | 1024 | 876M | **9 h 45 min** (done) |
| base | 122.7M | dim 768, 16 layers, 12 heads (4 KV) | 1024 | 2.45B | ~70 h (measured 10k tok/s); rented GPU, 6B tokens: [Stage 7](#stage-7-the-125m-model-on-a-rented-gpu) |

### Training data

The Stage 2 clean text plus 4 more Sangraha files, encoded with the 16k
tokenizer: 724M training tokens. Each training sequence is drawn from one
source with fixed probabilities; the bigger model reads 4 times more tokens,
so its mix leans on the largest source to avoid repeating small ones
([data.py](telugu_llm/pretrain/data.py)):

| Source | Train tokens | tiny mix | small mix |
|---|---:|---:|---:|
| Telugu web text (Sangraha file 0) | 87M | 46% | 10% |
| Telugu web text (Sangraha files 1-4) | 337M | | 47% |
| Telugu Wikipedia | 45M | 22% | 12% |
| Simple English Wikipedia | 72M | 15% | 14% |
| Romanized Telugu (Sangraha synthetic) | 90M | 6% | 7% |
| Telugu romanized by `romanize.py` | 66M | 6% | 6% |
| Panchangam text from the engine | 27M | 5% | 4% |

(The tiny run used the earlier, smaller romanized and Panchangam files:
14M and 9M tokens.)

### How a step works

Random windows from the mix (tiny: 32 × 512 tokens per step; small:
4 micro-batches of 8 × 1024 = 32k tokens per step), bfloat16
mixed precision, AdamW (β 0.9/0.95, weight decay 0.1 on matrices only),
gradient clipping at 1.0, learning rate warmed up over 2% of steps to its
peak (tiny 2e-3, small 1e-3), then cosine decay to 10%. Every 500 steps: validation loss per source on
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

### Result: small (44M)

4.3 times the parameters and 4.3 times the tokens. Validation loss on the
same held-out text (differences under ~0.05 are noise from sampling the
validation windows):

| Source | tiny (10M) | small (44M) | Perplexity, tiny → small |
|---|---:|---:|---:|
| Telugu web text | 4.13 | **3.44** | 62 → 31 |
| Telugu Wikipedia | 3.22 | **2.86** | 25 → 17 |
| English | 3.16 | **2.61** | 24 → 14 |
| Tenglish (Sangraha) | 3.30 | **2.74** | 27 → 15 |
| Tenglish (romanized) | 3.85 | **3.18** | 47 → 24 |
| Panchangam text | 0.33 | **0.22** | 1.4 → 1.2 |

Perplexity is e^loss: roughly how many tokens the model is choosing between
at each step. For Telugu web text it halved. The curve was flattening by the
end (mix loss 3.27 at step 13,500, 3.14 at 20,000, 3.06 at the end), as
expected with a learning rate that decays towards the end.

Samples from the final model (temperature 0.8):

* **హైదరాబాద్ నగరం** నడిబొడ్డున విలేకరి టి.వి. చౌదరి ఇంటిని కొనుగోలు చేశారు. ఈ సందర్భంగా ఆయన విలేకరులతో మాట్లాడుతూ తమ వ్యాపారంలో ఏమైందో తెలుసుకునేందుకు తాను ప్రయత్నిస్తానని చెప్పారు…
* **ఈ రోజు పంచాంగం** ప్రకారం ఈ రాశుల వారికి శుభ ఫలితాలొస్తాయని జ్యోతిష్య నిపుణులు చెబుతున్నారు. మకర రాశి : ఈరోజు ధనలాభం ఉంటుంది…
* **repu rahukalam**ga untundani, anduvalla manam aahaarangaa undaalani korukunte, aahaaram manchidi…
* **The capital of India**. It would become the district capital city of Uttar Pradesh. On 1 January 2018, it was banned…

Whole paragraphs now hold together: a news report keeps its subject, and a
"today's panchangam" prompt turns into the daily horoscope column that Telugu
news sites publish. The facts are still invented, which is exactly why the
model will call the engine for real timings instead of generating them.

Training ran from 21:55 to 07:41 on the laptop, with one restart from a
checkpoint at step 2,000. Log and settings:
[artifacts/pretrain/small/](artifacts/pretrain/small/). Weights: 167 MB, not in Git.

### Reproduce

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,data,train]"
python -m telugu_llm.pretrain.prepare               # ~16 min -> data/pretrain/*.bin
python -m telugu_llm.pretrain.train --preset tiny   # ~46 min on an RTX 4050 laptop
python -m telugu_llm.pretrain.train --preset small --batch-size 8 --accum 4   # ~10 h
python -m telugu_llm.pretrain.sample "ఈరోజు తిథి" -n 3
```

`--resume` continues from `checkpoints/<run>/last.pt`; `--max-steps 100`
is a quick smoke test. For a long run, start it from your own terminal
window: the trainer keeps Windows from idle-sleeping while it runs.

## Stage 4: Tool use

The pretrained model writes fluent Telugu but invents every fact. Stage 4
teaches it to *ask the engine* instead: for a Panchangam question it writes a
tool call, the engine answers, and the model turns the result into a reply.

```
user         repu vizag lo rahukalam eppudu?
tool call    {"date":"tomorrow","city":"visakhapatnam","fields":["rahu_kalam"]}
tool result  {"date":"2026-12-21","date_text":"21 Dec 2026","day":"Monday",...,"rahu_kalam":["07:52 AM - 09:15 AM"]}
assistant    repu (21 Dec 2026, Monday) Visakhapatnam lo rahukalam 07:52 AM - 09:15 AM.
```

### The tool

`panchangam(date, city, fields)` ([telugu_llm/agent/tool.py](telugu_llm/agent/tool.py)):

* `date` is `today`, `tomorrow`, `day_after_tomorrow`, `yesterday` or
  `YYYY-MM-DD`. The tool, not the model, turns "tomorrow" into a date:
  date arithmetic is exactly what a 44M model gets wrong. (Stage 5, round 2
  added `next_sunday`, `this_saturday`, `last_friday`, `+3`, `-7` and
  `12-25`, a month and day whose year the tool picks.)
* `city` is one of 15 cities; anything else returns `{"error":"unknown_city"}`.
* `fields`: any of 26 items (rahu_kalam, tithi, nakshatra, sunrise,
  good_times, summary, …). Only those come back, so a result is 20–370
  tokens and fits the 1,024-token context.

### Conversation format

The tokenizer reserved special tokens for this in Stage 2:

```
<|bos|><|system|>today: 2026-12-20 (Sunday). default city: hyderabad<|end|>
<|user|>repu rahukalam eppudu?<|end|>
<|assistant|><|tool_call|>{"date":"tomorrow",...}<|end|>
<|tool_result|>{...}<|end|>
<|assistant|>repu (21 Dec 2026, Monday) Hyderabad lo rahukalam 08:04 AM - 09:28 AM.<|end|>
```

The system line tells the model today's date, so "today" and a bare
"25 December" can be resolved. Loss is computed only on what the model must
write: the tool call and the answer (the mask in
[chat_format.py](telugu_llm/agent/chat_format.py)). The question and the tool
result are context; learning to predict them would waste capacity.

### Training data

40,000 conversations generated by [dataset.py](telugu_llm/agent/dataset.py),
each with a real engine result for a random "today" between 2018 and 2035:

| | |
|---|---|
| Languages | Telugu 40%, Tenglish 35%, English 25%; the answer is in the question's language |
| Question kinds | a time window (rahu kalam, varjyam, …), sunrise/sunset, tithi/nakshatra/yoga/karana, month/paksha/year, weekday, full summary, good times, bad times, two items at once |
| Dates | today, tomorrow, day after, yesterday (ఈరోజు/ee roju/ivala, రేపు/repu, ఎల్లుండి/ellundi, నిన్న/ninna), or written dates (25 డిసెంబర్, Dec 25, 25/12/2026, 25 december na) |
| Cities | 40% name one of 15 (with aliases: Vizag, Bezawada, Rajamandri, Bangalore, Madras); otherwise Hyderabad, the default |
| Variety | 3–10 question templates per kind and language, several names per item (రాహుకాలం, Rahu Kaal, raahukaalam); 30% of Tenglish questions are Telugu questions romanized with the Stage 2 romanizer |
| Edge cases | 5% chit-chat and off-topic (answered without the tool), 3% unknown cities (tool error, apology), no Abhijit muhurtham on Wednesdays |

Answers are written by code from the tool result, so every time in the
training data is correct; the model learns to copy times, never to produce
them. Validation is 1,000 more conversations: 500 with the training
phrasings, and 500 built only from question templates held out of training
(1 in 5), which tests whether the model learned the task or memorised
templates.

### Fine-tuning

[finetune.py](telugu_llm/agent/finetune.py) starts from the pretrained small
model (`checkpoints/small/best.pt`) and continues next-token training on the
conversations: batches of 16, padded, learning rate 2e-4 with warmup and
cosine decay, 2 epochs = 5,000 steps, **17 minutes** on the laptop.

| Step | Validation loss, seen phrasings | Unseen phrasings |
|---:|---:|---:|
| 0 (pretrained) | 4.00 | 4.07 |
| 500 | 0.013 | 0.019 |
| 1,500 (kept) | 0.0020 | **0.0069** |
| 5,000 | 0.00005 | 0.0109 |

The templated data is learned almost at once. After about half an epoch the
loss on held-out phrasings starts to rise while the training phrasings keep
improving: overfitting to the templates. The checkpoint with the lowest
validation loss (step 1,500) is kept.

### Result

[evaluate.py](telugu_llm/agent/evaluate.py) runs the real loop on the 1,000
validation conversations (greedy decoding): the model writes a tool call, the
engine runs it, and the model writes the answer. Full report with failures:
[artifacts/agent/eval.md](artifacts/agent/eval.md).

| | Tool call exactly right | Faithful | Complete | Answer identical to reference | Right language |
|---|---:|---:|---:|---:|---:|
| **All** | **96.1%** | **99.5%** | 97.3% | 95.4% | 99.8% |
| Seen phrasings | 99.4% | 99.2% | 98.1% | 97.0% | 100% |
| Unseen phrasings | 93.0% | 99.8% | 96.6% | 93.8% | 99.6% |
| Telugu | 97.4% | 100% | 96.5% | 96.6% | 100% |
| Tenglish | 92.1% | 99.4% | 97.7% | 95.0% | 99.4% |
| English | 99.6% | 98.9% | 97.8% | 94.4% | 100% |

* **Tool call exactly right**: date, city and fields all match. Dates are
  right 99.6% of the time and cities 99.2%; the misses are mostly *which
  field*, for unseen phrasings (e.g. "ఏ సమయం మంచిది?", "which time is good?",
  asked for bad times instead of good times).
* **Faithful**: every time in the answer appears in the tool result. 0.5%
  of answers change a digit while copying (09:04 → 09:05), almost all in the
  long good/bad-times lists. A model that generates times on its own would
  score close to 0% here.
* **Complete**: every time the reference answer gives is in the model's.
* Chit-chat and off-topic questions never triggered a tool call (100%).

Weak spots, by question kind: bad-times lists (63% identical: long lists of
similar lines, where a small model loses its place), good times (77%: the
held-out phrasings get confused with bad times). Single items, sunrise and
summaries are 96–100%.

Some questions from outside the training distribution, with "today" set to
20 Dec 2026:

| Question | Tool call | Answer |
|---|---|---|
| repu rahukalam eppudu? | tomorrow, hyderabad, rahu_kalam | repu (21 Dec 2026, Monday) Hyderabad lo rahukalam 08:04 AM - 09:28 AM. ✓ |
| ఈరోజు తిథి ఏమిటి? | today, hyderabad, tithi | ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో తిథి: ఏకాదశి 08:15 PM వరకు, తర్వాత ద్వాదశి… ✓ |
| What is the nakshatra today in Vizag? | today, visakhapatnam, nakshatra | Today, 20 Dec 2026 (Sunday), the nakshatra in Visakhapatnam is Ashwini until 02:56 PM… ✓ |
| mumbai lo repu rahukalam? | tomorrow, mumbai → error | sorry andi, mumbai ki naa daggara panchangam ledu. ee cities ki cheppagalanu: … ✓ |
| Who won the World Cup? | (none) | Sorry, I can only answer Panchangam questions. ✓ |
| next friday rahukalam? | **today**, … | Today's Rahu Kalam ✗ ("next friday" is not a supported date) |
| ugadi eppudu? | today, good_times | ✗ (festivals are not in the tool) |
| nenu ee roju pelli choopulu ki vellali, manchi time edi? | today, **paksha** | ✗ (free-form requests are unlike the templates) |

The model does what it was trained on very reliably and generalises to new
phrasings reasonably well, but it is not a general assistant: questions far
from the templates get a confident wrong tool call. More varied questions
(and dates like "next Friday" in the tool) are the obvious next step.

### Try it

```powershell
python -m telugu_llm.agent.chat "repu rahukalam eppudu?" --show-tool
python -m telugu_llm.agent.chat           # interactive
```

The chat uses the improved model from [round 3](#round-3-fine-tuning-data-aimed-at-the-remaining-mistakes)
(Stage 7); round 2's training commands are in [Stage 5](#round-2-fixing-what-the-evaluation-found). The Stage 4 numbers above come from the
first version of the generator and fine-tuning (commit `41894b6`).

Generation uses a KV cache (added to the model in this stage): each new
token attends to stored keys and values instead of re-running the whole
conversation. A test checks it gives exactly the same tokens as without.

Building the data also found a bug in the engine: on 10 Feb 2027 in
Hyderabad, a nakshatra boundary fell 0.46 seconds before the start of a
search window, the 1-second bisection placed it just after, and the
calculation failed. Fixed in `find_previous_crossing`, with a test.

## Stage 5: Evaluation

Stage 4's 96% was measured on questions from the same generator as the
training data. Stage 5 asks harder questions: how does the model do on
questions people would actually type, how much does the tool really help,
does size matter, and what did fine-tuning cost?

### What is measured

* **145 hand-written questions** ([questions.py](telugu_llm/eval/questions.py)),
  written freely instead of from templates and never used for training, all
  asked on Sunday 20 Dec 2026: ordinary paraphrases in Telugu, Tenglish and
  English (75), typos (12), Telugu script mixed with English words (12),
  questions inside a longer sentence (10), dates the model must work out
  ("next Sunday", "Christmas", "1 January", 10), cities the tool does not
  have (6), questions the tool cannot answer (festivals, horoscopes, 10) and
  chit-chat (10).
* **300 Stage 4 validation conversations** (150 seen phrasings, 150 unseen).
* **Correct answer**, the main score ([scoring.py](telugu_llm/eval/scoring.py)):
  compared with the engine's true values, the final answer has every time
  and name it should, and no time that is not true. It judges only the
  answer, so a model without the tool is scored on the same terms. Tests
  check that a perfect answer scores 100% on every question and that one
  wrong digit fails.
* Three models:
  - **small + tool**: the Stage 4 model, 44M parameters;
  - **tiny + tool**: the 10M model fine-tuned the same way (7 min);
  - **small, no tool**: the 44M model fine-tuned on the same 40,000
    conversations with the tool call and result removed, so it must answer
    from the question alone (9 min: no tool results, so shorter conversations).

### Results

Full report with every answer: [artifacts/eval/report.md](artifacts/eval/report.md).

| | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|
| Hand-written: **correct answer** | **79%** | 70% | 17% |
| Hand-written: right tool call (date, city, fields) | 76% | 69% | – |
| Validation, seen phrasings: correct | 99% | 98% | 21% |
| Validation, unseen phrasings: correct | 95% | 94% | 15% |
| Declines what it cannot answer | 19% | 38% | 31% |
| No tool for chit-chat | 60% | 60% | 70% |
| Answers in the question's language | 99% | 99% | 100% |

Hand-written questions by category, correct answers:

| Category | n | small + tool | tiny + tool | small, no tool |
|---|---:|---:|---:|---:|
| Paraphrases | 75 | 87% | 83% | 20% |
| Typos | 12 | 75% | 50% | 17% |
| Telugu + English mixed | 12 | 100% | 100% | 25% |
| Question inside a longer sentence | 10 | 80% | 30% | 0% |
| Dates to work out | 10 | **0%** | 0% | 0% |

What this says:

**1. The tool is what makes the answers right.** Same model, same
conversations: 79% correct with the tool, 17% without. What the no-tool
model *does* get right is revealing. It learned what can be read off the
date: across all 445 questions, the Telugu year (10/10) and month (9/11),
and Rahu Kalam about 40% of the time (it depends on the weekday and on sunrise and sunset, which change
smoothly with the season). Everything that depends on the Moon (tithi,
nakshatra, varjyam, amrita kalam) is 0%. A language model can pick up a
smooth pattern from 40,000 examples; it cannot calculate the Moon's
position.

**2. Real questions are harder than generated ones.** 95–99% on
validation, 79% on hand-written questions. The model generalises well to new
wording (87% on paraphrases, 100% on mixed Telugu and English) but breaks
on whatever the templates never showed:
* **Date arithmetic: 0 of 10.** "next sunday", "Christmas" and "3 రోజుల
  తర్వాత" all became *today*. "జనవరి 1" became 1 Jan **2026**, because
  training always put a written date in the current year.
* **It almost never says "I can't".** "ugadi eppudu?" fetched today's good
  times, "When is Diwali next year?" the Telugu year, and "Ongole lo ivala
  rahukalam" Hyderabad's Rahu Kalam. The only refusals it learned were
  for the six unknown cities in the training data.
* **Off-topic requests became tool calls**: "Write a poem about the moon"
  answered with Durmuhurtham.

**3. Size helps a little.** The 10M model trails by 9 points overall. The
gap is largest where the question takes more reading: inside a longer
sentence (80% vs 30%) and with typos (75% vs 50%).

### What fine-tuning cost

Loss on held-out pretraining text, the same text windows for each model:

| Text | small (pretrained) | small + tool | small, no tool |
|---|---:|---:|---:|
| Telugu web text | 3.50 | 6.44 | 9.30 |
| Telugu Wikipedia | 2.78 | 5.71 | 8.45 |
| English | 2.64 | 5.63 | 7.69 |
| Tenglish | 2.73 | 5.92 | 8.04 |

Fine-tuning **wiped out most of the general language ability** ("catastrophic
forgetting"): perplexity on Telugu text went from 33 to 630. The same prompt,
before and after:

* pretrained, **హైదరాబాద్ నగరం** → నుంచి ఉత్తరాది రాష్ట్రమైన కేరళకు వెళ్లే బస్సులు, ట్రాఫిక్‌ను మూసివేశారు…
* fine-tuned, **హైదరాబాద్ నగరం** → . ఈ నగరాలకు చెప్పగలను: హైదరాబాద్, విజయవాడ, విశాఖపట్నం, తిరుపతి…

The fine-tuned model can only say what the 40,000 conversations taught it.
For a single-purpose assistant that is not fatal, but it explains why the
model is brittle on anything unfamiliar. The usual remedies: mix
pretraining text into the fine-tuning batches, use a lower learning rate,
and train for fewer steps.

### Speed

The same 20 questions, one at a time, 44M model with KV cache:

| | Median per answer | 90th percentile | Tokens/s |
|---|---:|---:|---:|
| GPU (RTX 4050 laptop) | 0.73 s | 1.32 s | 94 |
| CPU (i7-13620H) | 0.67 s | 1.40 s | 97 |

The CPU is as fast as the GPU. With one question at a time, a model this
small spends its time on per-step overhead (launching many tiny GPU
operations for every token), not on arithmetic. For serving (Stage 6) that
means no GPU is needed. An answer takes 0.7 s, including the engine call.

### Round 2: fixing what the evaluation found

Three changes, then the same evaluation again:

1. **Dates go to the tool.** Instead of teaching the model arithmetic, the
   tool learned more date forms: `next_sunday`, `this_saturday`,
   `last_friday`, `+3`, `-7`, and `12-25` (a month and day; the tool picks the
   year, from 30 days ago to 11 months ahead, so "1 January" asked in
   December means next year). The model only has to recognise "వచ్చే
   ఆదివారం", "3 rojula tarvata" or "Independence Day" and write the token.
2. **Saying no.** About 5% of conversations are questions the tool cannot
   answer (festivals, horoscopes, "rahu kalam for the whole week"), answered
   with "Sorry, I can only give the Panchangam for one day…". Unknown cities
   grew from 6 to 30, and off-topic requests from 5 to about 12 per language.
   The Stage 5 test's own questions, cities (Ongole, Nalgonda, New York,
   Sydney) and holidays (Christmas, New Year) are kept out of training; 13
   generated questions that happened to match a test question exactly were
   dropped.
3. **Keep practising language.** Every fine-tuning step also trains on
   4 × 1,024 tokens of ordinary pretraining text ("replay"), at a lower
   learning rate (1e-4) for 1 epoch instead of 2. 14 minutes on the laptop.

| | Round 1 | **Round 2** |
|---|---:|---:|
| Hand-written: correct answer | 79% | **82%** |
| Hand-written: right tool call | 76% | **82%** |
| Dates to work out (10) | 0% | **80%** |
| Declines what it cannot answer (16) | 19% | **44%** |
| No tool for chit-chat (10) | 60% | 50% |
| Typos (12) | 75% | 58% |
| Question inside a longer sentence (10) | 80% | 60% |
| Validation, seen / unseen phrasings | 99% / 95% | 100% / 97% * |
| **Loss on Telugu web text** (pretrained: 3.50) | 6.44 | **3.55** |
| Loss on English (pretrained: 2.64) | 5.63 | **2.71** |
| Loss on Tenglish (pretrained: 2.73) | 5.92 | **2.77** |

\* Counting dates like "14 January" by the new rule. The Stage 4 validation
set expected this year's date; round 2 asks the tool, which picks next year's
when the date is more than 30 days past. The raw scores are 96% / 94%; all 11
differences are that, with the month, day, city and item right.

What changed:

* **Forgetting is gone.** Loss on ordinary text is within 0.07 of the
  pretrained model's, against roughly double after round 1, and accuracy
  did not suffer for it: replay is close to free here.
* **Dates work**: "next sunday", "3 రోజుల తర్వాత", "జనవరి 1", "last friday" and
  "వచ్చే వారం ఇదే రోజు" are now right. The two misses are Christmas and
  "New Year's Day": the model was never told their dates, which is the point
  of keeping them out.
* **Declining more than doubled**, but is still under half. It now refuses
  horoscopes, "amavasya eppudu?" (by analogy with pournami) and "next
  Ekadashi", but "ugadi eppudu?" still gets today's tithi and "Is today a
  good day to buy gold?" gets good times. Unknown cities from training
  (Mumbai, Delhi) are refused properly. Unseen ones are hit and miss: New
  York became Chicago (refused, for the wrong reason), Sydney was refused
  in the name of Adilabad, and Ongole and Nalgonda became Hyderabad and
  Khammam.
* **New mistakes came with the new skills.** 16 hand-written questions got
  better and 9 got worse. The worse ones mostly misread numbers and phrases
  as the new dates: "10 gantalaki" (at 10 o'clock) became the date 03-10,
  "పుట్టినరోజు ఈరోజు" (birthday today) became Children's Day, and "next
  month" became next Tuesday. Each
  category has only 10–12 questions, so a change of one or two questions
  moves it by 10–20 points.

Teaching a small model one thing nudges everything near it. The next round
would add counter-examples: times of day next to dates, "thanks" next to
greetings, and typos of the items. Then check the whole test set again.

Training detail worth knowing: the first round-2 runs slowed from 30k to 3k
tokens/s after a few hundred steps. A batch of the 16 longest conversations
(9,000 tokens, with a 16k vocabulary) needed 5.5 GB, and on a 6 GB laptop
GPU Windows quietly moves the overflow into system memory. Splitting each
batch into passes of at most 4,096 tokens (same gradient) brought the peak
to 3.0 GB and the speed back.

### Run it

```powershell
python -m telugu_llm.agent.finetune --no-tool --out checkpoints/notool-small               # 9 min
python -m telugu_llm.agent.finetune --base checkpoints/tiny/best.pt --out checkpoints/sft-tiny --lr 5e-4   # 7 min
python -m telugu_llm.eval.run       # ~20 min -> artifacts/eval/report.md
# round 2
python -m telugu_llm.agent.dataset  # -> data/sft2
python -m telugu_llm.agent.finetune --data data/sft2 --replay 1 --lr 1e-4 --epochs 1 --out checkpoints/sft2-small   # 14 min
python -m telugu_llm.eval.run --models "round 2"
```

`python -m telugu_llm.agent.chat` now uses the round-3 model (Stage 7).

### The published benchmark

The hand-written questions are on Hugging Face as a dataset,
[saikarthikabburi/telugu-panchangam-benchmark](https://huggingface.co/datasets/saikarthikabburi/telugu-panchangam-benchmark),
so that other models can be compared on them. It holds, for each question,
what it should get and the engine's true result for every acceptable tool
call, so scoring needs no engine; the tool's description (`tool.json`); a
scorer that needs only the Python standard library
([benchmark_score.py](telugu_llm/eval/benchmark_score.py), as `score.py`);
and the answers of the 44M, 125M and Gemma models and the no-tool baseline.
The export checks that `score.py` gives the same scores as `run.py` on every
saved answer of those models, and a test keeps them in step.

```powershell
python -m telugu_llm.eval.export_benchmark   # -> release/hf/telugu-panchangam-benchmark
```

## Stage 6: Serving

The model now runs as a small web service: a JSON API, a streaming chat page,
and a release bundle of just the files needed to run it.

```powershell
python -m telugu_llm.serve.export   # ~3 min -> release/telugu-panchangam-44m/
python -m telugu_llm.serve          # http://127.0.0.1:8000
```

Open http://127.0.0.1:8000 and ask a question. The answer appears as it is
written, and underneath is the engine call the model made, with its full
result one click away. So when the model misreads a question, you can see it.

### The API

| | |
|---|---|
| `POST /api/chat` | `{"question": "repu rahukalam eppudu?", "city": "vijayawada", "today": "2026-12-20"}` → answer, tool call, tool result, seconds, tokens. `city` (default city) and `today` are optional. |
| `POST /api/chat/stream` | the same request; [Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events) as they happen: `tool_call`, `tool_result`, `token` (pieces of the answer), `done` |
| `GET /api/cities` | the 15 cities, with Telugu and English names |
| `GET /health` | status, model, device, questions answered |

```powershell
curl.exe -s localhost:8000/api/chat -H "Content-Type: application/json" -d '{\"question\": \"repu rahukalam eppudu?\"}'
```

Bad requests get a 400 with a JSON error: a missing or overlong question
(500 characters), a default city the engine does not have, a malformed date.
Bodies are capped at 4 KB.

### How it works

* **Streaming.** The model's generation loop is now a generator
  (`Transformer.stream`). It yields each token as the KV cache produces it,
  and the agent turns those into events. Telugu letters often span two
  byte-level tokens, so a piece of text is held back while it ends halfway
  through a letter. `Agent.ask()` (used by the evaluation) runs the same
  stream, and gave word-for-word the same answers as before on the Stage 5
  questions.
* **One question at a time.** The server is Python's standard
  `http.server`, with a thread per connection and a lock around the model.
  For a 44M model that answers in under a second, a queue is simpler than
  batching. With 4 questions sent at once, all were answered in 2.9 s. A
  request that waits more than 30 s gets a 503.
* **CPU by default.** Stage 5 showed this model answers as fast on the CPU
  as on the GPU, so the server leaves the GPU free (`--device cuda` to change).
* **No new dependencies.** The server and page use only the standard
  library and the existing PyTorch model: no web framework, no JavaScript
  libraries, no fonts or CDNs. The page works offline.

Measured on the laptop CPU, over HTTP, 20 questions:

| | Median | Slowest |
|---|---:|---:|
| First words on screen | 0.36 s | |
| Full answer | 0.78 s | 1.62 s |

### The release bundle

`python -m telugu_llm.serve.export` writes `release/telugu-panchangam-44m/`:

| File | |
|---|---|
| `model.pt` | weights in float16, and the model config: 84 MB (training checkpoint: 167 MB) |
| `tokenizer.json` | the 16k tokenizer |
| `MODEL_CARD.md` | what the model is, how it was trained, how well it works, its limits |
| `manifest.json` | size and SHA-256 of every file |

Two things the export checks or fixes:

* **float16 must not cost accuracy.** The export runs all 145 hand-written
  questions on both versions and refuses to write a release if float16 gets
  more than one fewer right. Both got 110 right, with identical answers. A
  stricter check, identical answers on a few questions, failed at first.
  "Sunrise in Chennai tomorrow" changed, but it went from wrong (Yamagandam) to
  right (sunrise). Rounding can tip a question the model is unsure about
  either way, so accuracy is the useful test.
* **Tied weights stay tied.** The embedding and the output layer are one
  tensor. Converting each name to float16 separately made two copies, and the
  file grew from 84 to 100 MB. The export now converts each tensor once.

The server uses the release when it exists, and the round-3 checkpoint
otherwise. The release is not in Git (`release/` is ignored).

### Hugging Face format

Published at [saikarthikabburi/telugu-panchangam-44m](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m)
under CC-BY-SA-4.0, following the Wikipedia text in its training data. Since
27 Dec 2026 it is the round-3 model (Stage 7); round 2 is in the repo's history.
The pretrained model it was fine-tuned from is published separately as
[saikarthikabburi/telugu-44m-base](https://huggingface.co/saikarthikabburi/telugu-44m-base):
it continues text and is a starting point for other fine-tuning.

```powershell
pip install safetensors transformers
python -m telugu_llm.serve.export_hf --repo-id <user>/telugu-panchangam-44m   # ~2 min -> release/hf/
```

The model has the same parts as Llama, computed the same way, so
[export_hf.py](telugu_llm/serve/export_hf.py) only renames the weights, and
the result loads with `AutoModelForCausalLM` without this project's code. The
chat format becomes a chat template. The script accepts the folder only if it
matches the original on the 145 hand-written conversations: the same token
ids and the same next token at all 11,308 steps the model writes. It uploads
nothing. The engine is not included, so the model card shows how to install
it from this repository.

### Not done: a GGUF build for Ollama

The plan included converting the model for llama.cpp / Ollama. Two reasons
it was left out:

* **The tool loop would not move with it.** Ollama would run the model, but
  the engine call, running the tool and feeding back its result happen in
  this project's Python. An Ollama build would give answers with no real
  times in them, or need this server in front of it anyway.
* **The tokenizer is custom.** llama.cpp has to recognise the pre-tokenizer
  (here a Telugu-aware regex from Stage 2), which means patching its
  converter.

It is a good exercise in model formats, but it would not make this
assistant better.

## Stage 7: The 125M model on a rented GPU

The base preset (122.7M parameters) would take about 70 hours on the
laptop, so it is trained on one rented GPU. An RTX 4090 costs about
$0.34-0.45 an hour on GPU marketplaces (December 2026), and is the
cheapest way to train a model this size: bigger GPUs finish sooner but
cost more per token.

### How much data

The 20-tokens-per-parameter rule (Chinchilla) gives the best model for a
fixed amount of compute. A small model that will be used a lot is worth
training longer, so this one reads **6B tokens** (about 50 per parameter),
roughly a day on a 4090.

The 44M model's data has 723M distinct tokens: 6B would read the Telugu
web text 8 times. So Stage 7 adds data:

| New source | What | Tokens (about) |
|---|---|---:|
| te_sangraha_more | the other 36 of Sangraha's 41 verified Telugu files (12.3 GB) | 2.9B |
| te_latn_more | 4 more romanized-Telugu files from Sangraha | 0.36B |
| te_romanized_more | our romanizer on half of te_sangraha_extra | 0.25B |
| panchangam_more | 27,000 more generated days | 0.08B |

The mix (`--mix capped`, [data.py](telugu_llm/pretrain/data.py)) is worked
out from the token counts: each smaller source keeps its share but is read
at most 4 times (repeating data up to about 4 times costs little; see
Muennighoff et al. 2023, "Scaling Data-Constrained Language Models"), and
the rest goes to the Telugu web text, which is then read about 1.3 times.

| Source | Share | Times read |
|---|---:|---:|
| Telugu web text (3 Sangraha sources) | 74.2% | 1.34 |
| Telugu Wikipedia | 3.0% | 4.0 |
| Simple English Wikipedia | 4.8% | 4.0 |
| Romanized Telugu (4 sources) | 14.0% | 0.8-2.7 |
| Generated Panchangam text | 4.0% | 2.2 |

### Running it

Everything runs on the rented machine; nothing is uploaded from the laptop.
The data is rebuilt there from Hugging Face, and the check at the end of
`data.sh` confirms the older sources came out token for token the same as
the laptop's ([cloud/expected_tokens.json](cloud/expected_tokens.json)).

```bash
# 1. a Linux machine with one GPU (24 GB) and ~100 GB of disk
curl -fsSL https://raw.githubusercontent.com/abburisaikarthik/telugu-panchangam-llm/main/cloud/setup.sh | bash
cd /workspace/telugu-panchangam-llm        # or ~/telugu-panchangam-llm

bash cloud/data.sh                         # 2. download, clean, tokenize (27 min on 24 CPUs)
bash cloud/bench.sh                        # 3. speed and memory per batch size (~5 min)

hf auth login                              # 4. train (~21 h on an A40), with backups
REPO=your-user/telugu-panchangam-125m-checkpoints BATCH=32 bash cloud/train.sh
tail -f logs/train.log
```

Training runs in tmux, so it keeps going when you disconnect. Every 250
steps (about 30 minutes) it evaluates and writes a checkpoint, and a
second process uploads it to a private Hugging Face repo, keeping one
copy (older uploads are squashed). If the machine is lost, run the same
steps on a new one: `train.sh` restores the checkpoint and continues.

Settings: 524k tokens per step (32 sequences x 16 accumulation x 1024 on the A40),
11,445 steps, peak learning rate 6e-4 with 2% warmup and cosine decay to
10%, AdamW with weight decay 0.1, bf16, `torch.compile` (Linux only).

Cleaning and tokenizing run in parallel (`--workers`): each new Sangraha
file is cleaned in its own process (duplicates are removed within a file;
Sangraha is already deduplicated by its authors), and parts are tokenized
in parallel and joined in order, which gives exactly the same tokens as
one process (checked on Telugu Wikipedia split in two).

### Found on the way: the engine was wrong in other threads

Swiss Ephemeris keeps its settings per thread, and the engine set the
Lahiri ayanamsa once, at import. Any other thread got the library's
default zodiac, so nakshatra and yoga times came out about 1.5 hours off
(tithi and vara, which do not depend on it, were right). The chat server answers each
request in its own thread, so its nakshatra and yoga answers were wrong.
Now each thread sets the ayanamsa before its first calculation, and a
test checks that several threads give the same answers as one.

### Round 3: fine-tuning data aimed at the remaining mistakes

While the GPU rental waited, the round-2 model's 35 failures on the
hand-written questions were sorted into six kinds, and the conversation
generator was extended for each ([round3.py](telugu_llm/agent/round3.py)).
Round 2's fixed sentences were too few, so round 3 builds questions from
parts that combine:

| Mistake (round 2) | Example | Round 3 adds |
|---|---|---|
| Answers questions it should decline | "When is Diwali next year?" -> tool call for a Sunday | festivals, "next pournami", date ranges, muhurthams for events, "is X a good day to ...", horoscopes |
| Calls the tool for chit-chat | "ok thanks bye" -> Durmuhurtham | thanks and goodbyes; off-topic questions that say "today" |
| Swaps an unknown town for a known one | Ongole -> Hyderabad | 40 more towns the tool does not have |
| Reads a number as a date | "10 gantalaki interview" -> 10 March | a clause with a distracting number before or after the question |
| Answers one of two things asked | "rahukalam yamagandam cheppandi" | two items side by side without "and"; the city in a clause ("I'm in Guntur, ... there") |
| Typos, short forms | "rehu kalam", "Sunrise in Chennai today", "repati panchangam" | a misspelled word in 8% of questions; noun-phrase questions; "repati", "this evening" |

Two thirds of the data is still round 2. The Stage 5 questions are the
test, so none is taught: generated questions identical to one are
dropped (14 of 45,000), and the test's own festivals (Ugadi, Diwali,
ekadashi, amavasya), towns (Ongole, Nalgonda, New York, Sydney) and
phrases are left out of the parts; a test checks this.

Fine-tuned like round 2 (from the pretrained 44M model, 1 epoch, learning
rate 1e-4, with pretraining-text replay), 15 minutes on the laptop:

| Hand-written questions | Round 2 | Round 3 |
|---|---:|---:|
| Correct answer (119 with an answer) | 82% | 82% |
| Declined when it should (16) | 44% | **69%** |
| No tool for chit-chat (10) | 50% | **100%** |
| Right language | 98% | 100% |
| All 145 handled right | 110 (76%) | **118 (81%)** |
| Validation, seen / unseen phrasings | 96% / 94% | 95% / 92% |

Loss on ordinary text is unchanged (Telugu web text 3.56 vs 3.56), so
nothing was forgotten. Still wrong: towns it has never heard of (Ongole
became Hyderabad, Nalgonda became Khammam) and two unsupported questions
(Ugadi, naming a baby); telling a town on the list from one that is not
may need the bigger model. The full comparison is in
[artifacts/eval/report.md](artifacts/eval/report.md).

```powershell
python -m telugu_llm.agent.round3   # -> data/sft3 (2 min)
python -m telugu_llm.agent.finetune --data data/sft3 --replay 1 --lr 1e-4 --epochs 1 --out checkpoints/sft3-small   # 15 min
python -m telugu_llm.eval.run --models "round 3"
```

The chat, the server, the release bundle and the
[published model](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m)
now use round 3. In float16 it is right on the same 118 questions, and the
Hugging Face version gives the same next token at every step.

### Result: the 125M model

GPUs were scarce: the A40, L40S and A100 on Vultr showed as unavailable
for hours, and the A40 in London deployed on a retry. It cost $1.71 an hour
(plus 18% tax), paid from the $250 credit Vultr gives new accounts.

| Step | Time |
|---|---:|
| Download, clean and tokenize (4.51B distinct tokens; the older sources matched the laptop exactly) | 27 min |
| Benchmark: batch 32 at 82k tokens/s (19 GB), 16 at 77k, 8 at 70k | 5 min |
| Pretraining: 6B tokens, 11,445 steps, at 84k tokens/s | 20 h 40 min |
| Round-3 fine-tune (same data and settings as the 44M) | 12 min |
| Evaluation: 445 questions, 0.8 s per answer | 7 min |
| **All of it, server to deletion** | **about 25 h, $45** |

Loss on the same held-out windows as the 44M model
([report](artifacts/eval/report.md)):

| Text | small (44M) | base (125M) | Perplexity, 44M → 125M |
|---|---:|---:|---:|
| Telugu web text | 3.50 | **3.01** | 33 → 20 |
| Telugu Wikipedia | 2.78 | **2.51** | 16 → 12 |
| English | 2.64 | **2.44** | 14 → 11 |
| Tenglish (Sangraha) | 2.73 | **2.39** | 15 → 11 |
| Tenglish (romanized) | 3.14 | **2.60** | 23 → 13 |
| Panchangam text | 0.22 | **0.17** | 1.2 → 1.2 |

Its own validation mix fell from 3.43 at step 1,000 to 3.06 at step 3,000
and 2.80 at step 11,250 (`best.pt`). Samples at the end (temperature 0.8):

* **తెలుగు భాష**కి చెందిన ప్రముఖ కథా రచయితలలో ఒకరైన కాళీపట్నం రామారావు గారు 1921 లో ప్రచురించిన "యువోదయం" అనే కథా సంపుటికి…
* **రేపు హైదరాబాద్‌లో** జరిగే ఈ సమావేశంలో తెలంగాణ రాష్ట్ర ముఖ్యమంత్రి కల్వకుంట్ల చంద్రశేఖర రావు పాల్గొంటారు…

The sentences read like real Telugu news and literature, but the facts
are still made up: the first goes on to have Jawaharlal Nehru, as "chief
minister", release the 1921 book of a writer born in 1924.

Fine-tuned on round 3 exactly like the 44M model, and asked the same questions:

| Hand-written questions | 44M | 125M | Gemma 4 E2B |
|---|---:|---:|---:|
| Correct answer (119 with an answer) | 82% | 89% | **92%** |
| Declined when it should (16) | 69% | 88% | **94%** |
| No tool for chit-chat (10) | **100%** | 80% | **100%** |
| Right language | 100% | 100% | 100% |
| All 145 handled right | 118 (81%) | 128 (88%) | **134 (92%)** |
| Validation, seen / unseen phrasings | 95% / 92% | **96% / 94%** | 94% / 91% |

The bigger model is better at typos (75% vs 67%), follow-up context
(80% vs 60%), date arithmetic (80% vs 70%) and romanized Telugu (90%
vs 85%), and it declines Sydney, Ugadi and naming a baby, which the
44M model answered (Ongole and Nalgonda are still swapped for known cities). Of its 17 mistakes, the new ones are small talk that
gets a tool call ("Good evening!" got the day's good times, "ఈరోజు
వార్తలు ఏమిటి?" got the whole Panchangam) and easy questions it declined
("నేటి తిథి ఏది చెప్తారా?", "రాహుకాళం ఎప్పుడు"). Sunrise became sunset twice,
and Christmas became today. Fine-tuning cost it about 0.1 of text loss
(Telugu web text 3.01 → 3.12), still well below the 44M model's 3.50.

Published like the 44M model, converted to the Llama layout so that they
load with plain `AutoModelForCausalLM` (float16, 245 MB each):
[saikarthikabburi/telugu-panchangam-125m](https://huggingface.co/saikarthikabburi/telugu-panchangam-125m)
(fine-tuned, with the chat template) and
[saikarthikabburi/telugu-125m-base](https://huggingface.co/saikarthikabburi/telugu-125m-base)
(pretrained). In float16 the fine-tuned model is right on the same 128
questions with all 145 answers unchanged, and both converted models choose the
same next token as the originals at every step of the 145 answers. The full
training checkpoints, including the last step with its optimizer state, stay
in a private repo. Server logs: [artifacts/pretrain/base-a40/](artifacts/pretrain/base-a40/).

```bash
python -m telugu_llm.agent.round3                  # -> data/sft3 (3 min)
python -m telugu_llm.agent.finetune --base checkpoints/base/best.pt --data data/sft3 --replay 1 --lr 1e-4 --epochs 1 --out checkpoints/sft3-base
python -m telugu_llm.eval.run --models "base"
python -m telugu_llm.serve.export --ckpt checkpoints/sft3-base/best.pt --name telugu-panchangam-125m   # float16, checked
python -m telugu_llm.serve.export_hf --src release/telugu-panchangam-125m --out release/hf/telugu-panchangam-125m --repo-id <user>/telugu-panchangam-125m --card telugu_llm/serve/hf_125m_card.md --answers artifacts/eval/answers-base-tool-round-3.jsonl
```

## Stage 8: Fine-tuning a pretrained model (Gemma 4 E2B)

The 44M model learned Telugu from 876M tokens. A model pretrained by a lab
on far more text should understand questions better, so the same round-3
conversations were used to fine-tune one.

### Choosing the model

The candidates had to be open (no gated licence) and small enough for a
6 GB laptop GPU. On the [IndicLLMs](https://indicllms.com) Telugu
leaderboard, Google's [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B)
(Apache-2.0) is the best small model; Qwen3.5 0.8B and 2B were the
alternatives. Its tokenizer splits our conversations into about as many
tokens as our own 16k Telugu tokenizer (Telugu 208 vs 215 per conversation,
English 193 vs 228, Tenglish 192 vs 223), so Telugu text is not penalised.

### Fitting 5.1B parameters into 6 GB

Gemma 4 E2B is 5.1B parameters, but most of them are lookup tables:

| Part | Parameters | What was done |
|---|---:|---|
| Decoder, 35 layers | 1.90B | linear layers loaded in 4-bit (NF4), frozen; LoRA trained on top (QLoRA) |
| Token embedding (also the output layer) | 0.40B → 0.14B | vocabulary trimmed, kept in bfloat16 |
| Per-layer embeddings (35 × 256 per token) | 2.35B → 0.84B | vocabulary trimmed; never multiplied, only looked up, so read from the file on disk (memory-mapped) |
| Vision and audio encoders | 0.47B | removed |

**Removing layers.** The vision and audio encoders are unused for text and
were dropped. The 20 key/value-sharing decoder layers keep key/value weights
in the checkpoint that the model never uses; they are not loaded. The
decoder layers themselves all stay: removing trained layers would cost
quality that fine-tuning on 10,000 conversations cannot buy back.

**Trimming the vocabulary** ([gemma_vocab.py](telugu_llm/agent/gemma_vocab.py)).
Gemma's 262,144 tokens cover over 100 languages. Kept: every token used by
the fine-tuning and test texts, every token seen at least twice in 110M
characters of our corpus (Telugu web text and Wikipedia, Simple English
Wikipedia, romanized Telugu), the special tokens, the 256 byte tokens,
single letters, and every token that a kept token's BPE merges pass
through. That last rule matters: the first attempt kept only one merge
path per token and 115 test texts split differently ("Before" became
"B", "ef", "ore"). With it, 93,822 tokens are kept and:

* every training and test text splits into exactly the same tokens;
* for kept tokens the trimmed model's scores equal the full model's
  (largest difference 0.0000); text in other scripts falls back to bytes;
* the model file shrinks from 10.3 GB to 5.8 GB, and the output layer
  (one score per token per position) shrinks 2.8×. With the full vocabulary,
  training ran out of GPU memory and spilled into system RAM.

### Fine-tuning

[gemma.py](telugu_llm/agent/gemma.py): rank-16 LoRA on every attention and
feed-forward projection (24M trained parameters), 10,000 round-3
conversations, 1 epoch, batch 16, learning rate 2e-4, gradient
checkpointing. The chat format uses Gemma's own control tokens
(`<|turn>`, `<|tool_call>`, `<|tool_response>`), and only the tool call and
the answer are trained. 2 h 23 min on the laptop (13.7 s per step, peak
6 GB); validation loss fell from 2.38 to 0.0031.

### Result

| Hand-written questions | 44M, round 3 | Gemma 4 E2B, round 3 |
|---|---:|---:|
| Correct answer (119 with an answer) | 82% | **92%** |
| Right tool call | 82% | **92%** |
| Declined when it should (16) | 69% | **94%** |
| No tool for chit-chat (10) | 100% | 100% |
| Right language | 100% | 100% |
| All 145 handled right | 118 (81%) | **134 (92%)** |
| Validation, seen / unseen phrasings | 95% / 92% | 94% / 91% |
| Seconds per answer (laptop GPU) | 2.4 | 8.2 |

It reads paraphrases (99% vs 87%) and English questions (100% vs 70%)
far better, and the 44M model's remaining mistakes are gone: Ongole,
Nalgonda and Sydney are declined as towns the engine does not have, and so
are "ugadi eppudu?" and naming a baby. Its 11 mistakes are different ones:

* **Typos make it decline**: "rahukalm eppudu", "panchangm cheppu",
  "రాహుకాళం ఎప్పుడు" and "rehu kalam repu" (which became the field
  `repu_kalam`). Round 3 taught it to decline many things, and a
  misspelled word now looks like one of them. More typo examples would
  be the next round.
* Questions wrapped in a story: "nanna garu adugutunnaru ivala e tithi ani"
  became the town "adugupuram"; "satyanarayana vratam" got only the weekday.
* Date arithmetic: "sankranti roju (jan 14)" became 14 October; "వచ్చే వారం
  ఇదే రోజు" (same day next week) was declined.
* One horoscope question got Rahu Kalam instead of a decline.

On the 300 generated validation conversations both models are equal
(94% vs 95%): the generated data is easy, and the difference only shows on
questions written by a person.

```powershell
python -m telugu_llm.agent.gemma_vocab                 # trimmed text-only model -> checkpoints/hf/gemma-4-E2B-te
python -m telugu_llm.agent.gemma train                 # 2 h 23 min -> checkpoints/gemma-e2b-sft3
python -m telugu_llm.eval.run --models "Gemma"         # 1 h
python -m telugu_llm.serve.export_gemma                # LoRA folded in -> release/hf/telugu-panchangam-gemma4-e2b
```

`gemma_vocab` needs the downloaded [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B)
in `checkpoints/hf/gemma-4-E2B` (10.3 GB).

### Published

[saikarthikabburi/telugu-panchangam-gemma4-e2b](https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b):
the LoRA matrices folded into the weights (W + 2·B·A), so it loads with
plain `AutoModelForCausalLM` (5.8 GB, bfloat16), with a chat template for
this project's conversation format. Before upload, the released file was
asked the 145 questions again: 132 right, in bfloat16 and loaded in 4-bit
with plain `transformers`, against 134 before folding. Folding is not exact
because training saw the 4-bit-rounded weights under the LoRA. Folding into
those rounded weights instead gives the exact model in bfloat16, but
loading it in 4-bit (as a 6 GB GPU must) rounds each weight back to its old
4-bit value, the small LoRA change disappears, and it got 10 right.

The trimmed model before fine-tuning is published too, as a starting point
for other Telugu or English fine-tunes on a small GPU:
[saikarthikabburi/gemma-4-e2b-te-trimmed](https://huggingface.co/saikarthikabburi/gemma-4-e2b-te-trimmed)
(Google's weights, unchanged apart from what was removed).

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
  agent/               Stage 4: tool, chat format, conversation generator,
                       fine-tuning, chat loop, evaluation
    gemma.py           Stage 8: Gemma 4 E2B QLoRA fine-tuning and agent
    gemma_vocab.py     Stage 8: text-only Gemma with a trimmed vocabulary
  eval/                Stage 5: hand-written questions, scoring, model comparison;
                       export_benchmark.py, benchmark_score.py, benchmark_card.md:
                       the published benchmark
  serve/               Stage 6: HTTP server, chat page (static/), release export,
                       Hugging Face export and model card;
                       export_gemma.py, gemma_card.md, gemma_trimmed_card.md (Stage 8)
  pretrain/backup.py   Stage 7: checkpoint backup to a private Hugging Face repo
  serve/hf_125m_card.md, hf_125m_base_card.md  Stage 7: the 125M model cards
cloud/                 Stage 7: setup, data, benchmark and training scripts
artifacts/tokenizer/   trained tokenizers and report
artifacts/pretrain/    training logs and settings (base-a40/: the 125M run)
artifacts/agent/       fine-tuning log, evaluation report
artifacts/eval/        Stage 5 report and every model answer
tests/
  test_published.py    engine vs. a published panchangam
  test_invariants.py   engine properties that must always hold
  test_tokenizer.py    pre-tokenization, cleaning, trained tokenizer
  test_romanize.py     Telugu -> Tenglish rules
  test_model.py        model shapes, causality, RoPE, KV cache, sizes, can it learn
  test_agent.py        tool, chat format and loss mask, generated data, batching
  test_eval.py         hand-written questions are valid, the scorer is fair
  test_serve.py        API routes, streaming, bad requests, Telugu text pieces
  test_export_hf.py    Hugging Face version: same logits, same chat tokens
  test_stage7.py       capped mix, per-file cleaning, parallel tokenizing, backup
  test_round3.py       round-3 data: shapes, tool calls, no test question taught
  test_gemma.py        Gemma chat format and loss mask, memory-mapped embeddings
  test_benchmark.py    the published benchmark's scorer agrees with run.py
data/                  downloaded and cleaned text (not in Git)
release/               Stage 6 release bundle (not in Git)
```
