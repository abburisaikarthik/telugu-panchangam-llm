---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
language:
  - te
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: google/gemma-4-E2B
tags:
  - telugu
  - gemma4
  - vocabulary-trimming
---

# Gemma 4 E2B, text only, Telugu + English vocabulary

[Google's Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B) with
the parts a Telugu and English text model does not need removed. Nothing
was trained: the weights that remain are Google's, unchanged. This is
not an official Google release.

It is the starting point that
[telugu-panchangam-gemma4-e2b](https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b)
was fine-tuned from. Use it to fine-tune Gemma 4 E2B for Telugu or English
on a small GPU.

| | Gemma 4 E2B | This model |
|---|---:|---:|
| Parameters | 5.12B | 2.88B |
| File (bfloat16) | 10.3 GB | 5.8 GB |
| Vocabulary | 262,144 tokens | 93,822 tokens |
| Inputs | text, images, audio | text |

## What was removed

* **The vision and audio encoders** (0.47B parameters).
* **168,322 tokens**, along with their rows in the token embedding and the
  per-layer embeddings (35 × 256 numbers per token, the largest part of
  Gemma 4 E2B). Kept:
  * every token seen at least twice in 110M characters of Telugu web text,
    Telugu Wikipedia, Simple English Wikipedia and romanized Telugu;
  * every token in the
    [project's](https://github.com/abburisaikarthik/telugu-panchangam-llm)
    fine-tuning and test conversations;
  * all special tokens, the 256 byte tokens and single letters;
  * every token that the tokenizer's merges pass through on the way to a
    kept token, so text splits the same way as before.

The decoder (35 layers, 1.90B parameters) is untouched.

## Checks

* Telugu, English and romanized Telugu text splits into exactly the same
  tokens as with Gemma's full tokenizer, tested on held-out corpus lines and
  45,000 conversations.
* On kept tokens the model's scores equal the full model's (largest
  difference 0.0000). The top-scoring token is the same at 96 to 99% of
  positions; at the rest the full model preferred a token that was removed.
* Text in other scripts still works through the byte tokens, but takes
  many more tokens, and the model has lost those languages' whole-word
  tokens. Use the original model for them.

`kept_token_ids.json` lists, for each new token id, its id in Gemma 4 E2B.

## Use it

It is a base model: it continues text and has not been instruction-tuned.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "saikarthikabburi/gemma-4-e2b-te-trimmed"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")

enc = tok("హైదరాబాద్ తెలంగాణ రాష్ట్ర రాజధాని. ఇది", return_tensors="pt").to(model.device)
print(tok.decode(model.generate(**enc, max_new_tokens=30, do_sample=False)[0], skip_special_tokens=True))
```

```
హైదరాబాద్ తెలంగాణ రాష్ట్ర రాజధాని. ఇది తెలంగాణ రాష్ట్రంలోనే కాదు, భారతదేశంలోనే అత్యంత వేగంగా అభివృద్ధి చెందుతున్న నగరాలలో ఒకటి. ...
```

On a 6 GB GPU, load it in 4-bit with `bitsandbytes`:
`quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["embed_tokens", "lm_head", "per_layer_model_projection"])`.
That is how the fine-tuned model was trained with QLoRA in 2 h 23 min on
an RTX 4050 laptop GPU.

Made with
[gemma_vocab.py](https://github.com/abburisaikarthik/telugu-panchangam-llm/blob/main/telugu_llm/agent/gemma_vocab.py).

## Licence

[Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license), as Gemma 4.
The weights are Google's, with parts removed as described above.
