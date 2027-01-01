---
license: cc-by-sa-4.0
language:
  - te
  - en
pipeline_tag: text-generation
datasets:
  - ai4bharat/sangraha
  - wikimedia/wikipedia
tags:
  - telugu
  - panchangam
  - tool-calling
  - function-calling
  - small-language-model
  - trained-from-scratch
  - pytorch
---

# Telugu Panchangam 125M

A 122.7M-parameter Llama-style language model, trained from scratch on 6B
tokens, that answers Telugu Panchangam (పంచాంగం) questions in Telugu,
English and romanized Telugu ("repu rahukalam eppudu?"). It is the bigger
sibling of [telugu-panchangam-44m](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m),
fine-tuned on the same conversations.

**This model does not know the Panchangam. It needs a tool.** It writes a
tool call, a separate calculation engine works out the times, and the model
turns the result into an answer. The engine is in the
[GitHub project](https://github.com/abburisaikarthik/telugu-panchangam-llm).
Without it, do not trust any time or date the model writes.

## Files

These are the PyTorch checkpoints from training, loaded with the project's own
code (not `transformers`):

| File | What |
|---|---|
| `sft3-base/best.pt` | **the fine-tuned model**: answers questions with the tool (491 MB) |
| `best.pt` | the pretrained model, before fine-tuning: continues text (491 MB) |
| `last.pt` | the last pretraining step with the optimizer state, to train further (1.5 GB) |
| `tokenizer/telugu-bpe-16k.json` | the tokenizer (16,384 tokens) |
| `config.json`, `log.jsonl` | pretraining settings and log (loss, samples every 250 steps) |
| `sft3-base/log.jsonl` | fine-tuning log |

## Use it

```
pip install torch huggingface_hub "telugu-panchangam @ git+https://github.com/abburisaikarthik/telugu-panchangam-llm"
```

```python
from datetime import date
from huggingface_hub import hf_hub_download
from telugu_llm.agent.chat import Agent

repo = "saikarthikabburi/telugu-panchangam-125m-checkpoints"
agent = Agent(hf_hub_download(repo, "sft3-base/best.pt"),
              tokenizer=hf_hub_download(repo, "tokenizer/telugu-bpe-16k.json"))

q = "Repu nenu Vijayawada lo 10 gantalaki interview ki veltunna, aa time lo rahukalam undemo cheppandi"
turn = agent.ask(q, date(2026, 12, 20))         # leave out the date for today in India
print(turn.tool_call)                           # what the model asked the engine
print(turn.answer)
```

```
{'date': 'tomorrow', 'city': 'vijayawada', 'fields': ['rahu_kalam']}
repu (21 Dec 2026, Monday) Vijayawada lo rahukalam 07:54 AM - 09:18 AM.
```

The default city is Hyderabad. `Agent` runs the
tool loop: the model's tool call goes to the engine, and the engine's result
goes back to the model for the reply. It handles one question at a time, not a
longer chat.

## Results

145 hand-written questions, none of them used in training, against the 44M
model and Google's Gemma 4 E2B fine-tuned on the same conversations:

| | This model (125M) | [44M](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m) | [Gemma 4 E2B](https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b) (5.1B) |
|---|---:|---:|---:|
| Correct answer (119 questions that have one) | 89% | 82% | **92%** |
| Declines when it should (16 questions) | 88% | 69% | **94%** |
| Answers small talk without calling the tool (10 questions) | 80% | **100%** | **100%** |
| All 145 handled right | 128 (88%) | 118 (81%) | **134 (92%)** |
| 300 generated validation questions, seen / unseen phrasings | **96% / 94%** | 95% / 92% | 94% / 91% |

"Correct" means every time and name in the answer is right and no time is
made up. The author wrote the questions, and the small categories move by
several points for each question.

An answer takes about 0.8 s on an NVIDIA A40.

## Limits

* **It can misread a question and answer confidently.** It mixed up sunrise
  and sunset twice, and read "Christmas" as today. Show the tool call next to
  the answer.
* **It sometimes calls the tool for small talk** ("Good evening!" got the
  day's good times) and sometimes declines an easy question
  ("రాహుకాళం ఎప్పుడు", with a typo).
* A town it has never heard of can still be swapped for a city it knows
  (Ongole became Hyderabad), so check the city in the tool call.
* The tool covers 15 cities: 13 in Andhra Pradesh and Telangana, plus Chennai and
  Bengaluru.
* Panchangams differ between traditions and publishers. Check with a priest or
  a printed Panchangam before relying on a time for a ceremony.
* It is not a general chat model. It was pretrained on web text and has had no
  safety training, so free-form output can be wrong or offensive.

## Model

| | |
|---|---|
| Architecture | Llama-style: RMSNorm, RoPE, SwiGLU, grouped-query attention, tied embeddings |
| Size | 16 layers, width 768, 12 query and 4 key/value heads, feed-forward 2,304 |
| Parameters | 122,708,736 |
| Context | 1,024 tokens |
| Tokenizer | byte-level BPE, 16,384 tokens, trained for this project |
| Weights | PyTorch state dict, float32 |

## Training

1. **Pretraining:** 6B tokens (11,445 steps of 524k tokens) in 20 h 40 min on
   one rented NVIDIA A40, at 84k tokens/s. Peak learning rate 6e-4, cosine decay
   to 10%, AdamW, bf16, `torch.compile`. `best.pt` is step 11,250.
2. **Fine-tuning:** about 45,000 generated question, tool call and answer
   conversations, 1 epoch at learning rate 1e-4, with pretraining text mixed
   into every step so that it keeps its Telugu. 12 minutes on the same GPU.

Pretraining, fine-tuning and evaluation cost about $45 of rented GPU time.

Loss on held-out text (lower is better), same windows for both models:

| Text | 44M | 125M |
|---|---:|---:|
| Telugu web text (Sangraha) | 3.50 | **3.01** |
| Telugu Wikipedia | 2.78 | **2.51** |
| English (Simple Wikipedia) | 2.64 | **2.44** |
| Romanized Telugu | 3.14 | **2.60** |

| Data | Licence |
|---|---|
| [AI4Bharat Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha): Telugu web text and romanized Telugu | CC-BY-4.0 |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia): Telugu and Simple English | CC-BY-SA-3.0 |
| [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar): word pairs, for romanized spellings | CC-BY |
| Panchangam text and conversations generated with the project's engine | made for this project |

The text was cleaned, filtered and partly romanized before training.

## Licence

The weights are released under [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/),
following the share-alike licence of the Wikipedia text. This covers only the
files here, not the engine, which uses
[Swiss Ephemeris](https://www.astro.com/swisseph/) and its own licence terms.
