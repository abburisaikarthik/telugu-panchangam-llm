---
license: cc-by-sa-4.0
language:
  - te
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: saikarthikabburi/telugu-44m-base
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

# Telugu Panchangam 44M

A 43.8M-parameter Llama-style language model, trained from scratch on a
laptop GPU, that answers Telugu Panchangam (పంచాంగం) questions in Telugu,
English and romanized Telugu ("repu rahukalam eppudu?").

**This model does not know the Panchangam. It needs a tool.** It writes a
tool call, a separate calculation engine works out the times, and the model
turns the result into an answer. The engine is not part of this download; it
is in the [GitHub project](https://github.com/abburisaikarthik/telugu-panchangam-llm).
Without it, do not trust any time or date the model writes.

It is a fine-tune of [telugu-44m-base](https://huggingface.co/saikarthikabburi/telugu-44m-base),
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

145 hand-written questions, none of them used in training:

| | This model | Same base model, fine-tuned without the tool |
|---|---:|---:|
| Correct answer (119 questions that have one) | **82%** | 17% |
| Declines when it should (16 questions) | 69% | 31% |
| Answers small talk without calling the tool (10 questions) | 100% | 70% |
| All 145 handled right | 118 (81%) | |

"Correct" means every time and name in the answer is right and no time is
made up. The author wrote the questions, and the small categories move by
several points for each question.

On a laptop CPU (Intel i7-13620H) an answer takes about 0.8 s.

## Limits

* **It can misread a question and answer confidently.** It may ask the tool
  for the wrong item, date or city. Show the tool call next to the answer, as
  the project's chat page does.
* **It sometimes fails to decline.** Asked about something it does not support,
  it says no about two times in three. A town it has never heard of is the
  weak spot: it can swap it for a city it knows (Ongole became Hyderabad),
  so check the city in the tool call.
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
| Size | 12 layers, width 512, 8 query and 4 key/value heads, feed-forward 1,408 |
| Parameters | 43,790,848 |
| Context | 1,024 tokens |
| Tokenizer | byte-level BPE, 16,384 tokens, trained for this project |
| Weights | float16 `safetensors` (loads as float32) |

It was written and trained in plain PyTorch, then converted to the Llama
layout. The converted model picks the same next token as the original at every
step of the 145 test answers.

## Training

1. **Pretraining:** 876M tokens in 9 h 45 min on one RTX 4050 laptop GPU (6 GB).
2. **Fine-tuning:** about 45,000 generated question, tool call and answer
   conversations, for 15 minutes, with pretraining text mixed in so that it
   keeps its Telugu.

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
