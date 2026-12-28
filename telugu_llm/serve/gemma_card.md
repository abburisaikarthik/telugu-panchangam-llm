---
license: apache-2.0
language:
  - te
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: google/gemma-4-E2B
base_model_relation: finetune
tags:
  - telugu
  - panchangam
  - tool-calling
  - function-calling
  - gemma4
  - lora
---

# Telugu Panchangam, Gemma 4 E2B

[Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) fine-tuned to answer
Telugu Panchangam (పంచాంగం) questions in Telugu, English and romanized Telugu
("repu rahukalam eppudu?") by calling a calculation engine.

It is the larger sibling of
[telugu-panchangam-44m](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m),
a 44M model trained from scratch. Both were fine-tuned on the same conversations.

**This model does not know the Panchangam. It needs a tool.** It writes a
tool call, a separate engine works out the times, and the model turns the
result into an answer. The engine is in the
[GitHub project](https://github.com/abburisaikarthik/telugu-panchangam-llm).
Without it, do not trust any time or date the model writes.

## Use it

```
pip install torch transformers accelerate "telugu-panchangam @ git+https://github.com/abburisaikarthik/telugu-panchangam-llm"
```

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from telugu_llm.agent import tool                                  # the Panchangam engine
from telugu_llm.agent.chat_format import dumps, system_prompt

name = "saikarthikabburi/telugu-panchangam-gemma4-e2b"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")

def generate(messages):
    enc = tok.apply_chat_template(messages, return_tensors="pt", return_dict=True).to(model.device)
    return model.generate(**enc, max_new_tokens=200)[0, enc["input_ids"].shape[1]:]

today = tool.today_ist()
messages = [{"role": "system", "content": system_prompt(today, "hyderabad")},
            {"role": "user", "content": "repu rahukalam eppudu?"}]

out = generate(messages)
if out[0] == tok.convert_tokens_to_ids("<|tool_call>"):            # the model asks for the tool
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

In bfloat16 the weights take 5.8 GB of GPU memory. On a smaller GPU, load it in
4-bit with `bitsandbytes`:
`quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["embed_tokens", "lm_head", "per_layer_model_projection"])`.
It answers the same in both: see the results.

The system message must look exactly like
`today: 2026-12-20 (Sunday). default city: hyderabad`. The model was trained
only with that form. It handles one question at a time, not a longer chat.
The chat template is this project's own conversation format, not Gemma's.

## Results

145 hand-written questions, none of them used in training:

| | This model | [44M model](https://huggingface.co/saikarthikabburi/telugu-panchangam-44m), same data |
|---|---:|---:|
| Correct answer (119 questions that have one) | **92%** | 82% |
| Declines when it should (16 questions) | **94%** | 69% |
| Answers small talk without calling the tool (10 questions) | 100% | 100% |
| Answers in the language of the question | 100% | 100% |
| All 145 handled right | **134 (92%)** | 118 (81%) |
| Seconds per answer, RTX 4050 laptop GPU | 8.2 (4-bit) | 2.4 |

By language, correct answers: Telugu 94%, English 100%, romanized Telugu 80%,
mixed 100%.

These numbers are for the model as trained: 4-bit Gemma weights with the
LoRA matrices on top. In this file the LoRA is folded into the original
bfloat16 weights, which is not exactly the same model: it gets **132 of the
145 right (91%)**, in bfloat16 and in 4-bit, two fewer. (Folding into the
4-bit-rounded weights instead is exact in bfloat16, but loading that in
4-bit rounds the weights back and erases the fine-tuning.)

"Correct" means every time and name in the answer is right and no time is
made up. The author wrote the questions, and the small categories move by
several points for each question.

## Limits

* **Misspelled questions can make it decline.** "rahukalm eppudu",
  "panchangm cheppu" and "రాహుకాళం ఎప్పుడు" got "sorry, I can't answer
  that": 4 of its 11 mistakes. It learned to decline from many examples,
  and a typo can look like an unsupported question.
* **It can misread a question and answer confidently.** It may ask the tool
  for the wrong item, date or city ("sankranti roju (jan 14)" became 14
  October). Show the tool call next to the answer.
* Once it answered a horoscope question with Rahu Kalam instead of declining.
* The tool covers 15 cities: 13 in Andhra Pradesh and Telangana, plus Chennai and
  Bengaluru.
* Panchangams differ between traditions and publishers. Check with a priest or
  a printed Panchangam before relying on a time for a ceremony.
* Fine-tuning taught it only this task. Other questions get Gemma's base model
  behaviour, which has had no instruction or safety tuning.

## What was changed from Gemma 4 E2B

The first two steps are published on their own as
[gemma-4-e2b-te-trimmed](https://huggingface.co/saikarthikabburi/gemma-4-e2b-te-trimmed),
the model this one was fine-tuned from.

* **Text only.** The vision and audio encoders (0.47B parameters) are removed.
* **Vocabulary trimmed from 262,144 to 93,822 tokens**, keeping what Telugu,
  English and romanized Telugu text uses (counted on 110M characters of the
  project's corpus), every special token, the 256 byte tokens, and every
  token a kept merge needs. Every text in the training and test data splits
  into exactly the same tokens as with the full vocabulary, and the model's
  scores for the kept tokens are unchanged. Text with other scripts still
  works through the byte tokens, but takes more tokens. This shrinks the
  per-layer embedding table from 2.35B to 0.84B parameters and the file from
  10.3 GB to 5.8 GB.
* **Fine-tuned with QLoRA**: base weights frozen in 4-bit, rank-16 LoRA on
  every attention and feed-forward projection (24M trained parameters),
  10,000 conversations, 1 epoch, learning rate 2e-4, batch 16, on one
  RTX 4050 laptop GPU (6 GB) in 2 h 23 min. The LoRA weights are folded
  into this checkpoint, so it loads as an ordinary `Gemma4ForCausalLM`.

| | |
|---|---|
| Architecture | `Gemma4ForCausalLM`, 35 layers, width 1,536 |
| Parameters | 2.88B (1.90B decoder, 0.14B token embedding, 0.84B per-layer embedding) |
| Vocabulary | 93,822 tokens |
| Weights | bfloat16 `safetensors`, 5.8 GB |

## Training data

About 45,000 generated question, tool call and answer conversations, of which
10,000 were used, made with the project's engine and a phrasing generator
([round3.py](https://github.com/abburisaikarthik/telugu-panchangam-llm/blob/main/telugu_llm/agent/round3.py)):
Panchangam questions in three languages, questions it should decline,
small talk, towns the engine does not cover, typos. Only the tool call and
the answer are trained.

## Licence

[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), as Gemma 4. This
covers only the files here, not the engine, which uses
[Swiss Ephemeris](https://www.astro.com/swisseph/) and its own licence terms.
