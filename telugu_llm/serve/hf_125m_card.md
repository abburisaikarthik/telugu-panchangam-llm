---
license: cc-by-sa-4.0
language:
  - te
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: saikarthikabburi/telugu-125m-base
base_model_relation: finetune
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
---

# Telugu Panchangam 125M

A 122.7M-parameter Llama-style language model, trained from scratch on 6B
tokens on one rented GPU, that answers Telugu Panchangam (పంచాంగం) questions
in Telugu, English and romanized Telugu ("repu rahukalam eppudu?"). It is the
bigger sibling of [telugu-panchangam-44m](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m),
fine-tuned on the same conversations.

**This model does not know the Panchangam. It needs a tool.** It writes a
tool call, a separate calculation engine works out the times, and the model
turns the result into an answer. The engine is not part of this download; it
is in the [GitHub project](https://github.com/abburisaikarthik/telugu-panchangam-llm).
Without it, do not trust any time or date the model writes.

It is a fine-tune of [telugu-125m-base](https://huggingface.co/saikarthikabburi/telugu-125m-base),
the same model after pretraining only, before it learned to call the tool.

## Use it

```
pip install torch transformers "telugu-panchangam @ git+https://github.com/abburisaikarthik/telugu-panchangam-llm"
```

```python
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from telugu_llm.agent import tool                                  # the Panchangam engine
from telugu_llm.agent.chat_format import dumps, system_prompt

name = "{repo_id}"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

def generate(messages):
    enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    return model.generate(**enc)[0, enc["input_ids"].shape[1]:]

today = tool.today_ist()
messages = [{"role": "system", "content": system_prompt(today, "hyderabad")},
            {"role": "user", "content": "repu rahukalam eppudu?"}]

out = generate(messages)
if out[0] == tok.convert_tokens_to_ids("<|tool_call|>"):           # the model asks for the tool
    call = tok.decode(out, skip_special_tokens=True)
    print("tool call:", call)
    result = tool.run(json.loads(call), today)                     # the engine answers
    messages += [{"role": "tool_call", "content": call},
                 {"role": "tool_result", "content": dumps(result)}]
    out = generate(messages)                                       # the model writes the reply
print(tok.decode(out, skip_special_tokens=True))
```

```
tool call: {"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}
repu (21 Dec 2026, Monday) Hyderabad lo rahukalam 08:04 AM - 09:28 AM.
```

The output above is for a question asked on 20 December 2026.

The system message must look exactly like
`today: 2026-12-20 (Sunday). default city: hyderabad`. The model was trained
only with that form. It handles one question at a time, not a longer chat.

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

## Limits

* **It can misread a question and answer confidently.** It mixed up sunrise
  and sunset twice, and read "Christmas" as today. Show the tool call next to
  the answer, as the project's chat page does.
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
| Architecture | `LlamaForCausalLM`: RMSNorm, RoPE, SwiGLU, grouped-query attention, tied embeddings |
| Size | 16 layers, width 768, 12 query and 4 key/value heads, feed-forward 2,304 |
| Parameters | 122,708,736 |
| Context | 1,024 tokens |
| Tokenizer | byte-level BPE, 16,384 tokens, trained for this project |
| Weights | float16 `safetensors` (loads as float32) |

It was written and trained in plain PyTorch, then converted to the Llama
layout. The converted model picks the same next token as the original at every
step of the 145 test answers.

## Training

1. **Pretraining:** 6B tokens in 20 h 40 min on one rented NVIDIA A40
   ([telugu-125m-base](https://huggingface.co/saikarthikabburi/telugu-125m-base)).
2. **Fine-tuning:** about 45,000 generated question, tool call and answer
   conversations, 1 epoch at learning rate 1e-4, with pretraining text mixed
   into every step so that it keeps its Telugu. 12 minutes on the same GPU.

Pretraining, fine-tuning and evaluation cost about $45 of rented GPU time.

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
