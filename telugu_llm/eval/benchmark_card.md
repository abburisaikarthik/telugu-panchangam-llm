---
license: cc-by-4.0
language:
  - te
  - en
pretty_name: Telugu Panchangam Benchmark
task_categories:
  - question-answering
  - text-generation
tags:
  - telugu
  - panchangam
  - tool-calling
  - function-calling
  - code-mixed
  - romanized-telugu
  - benchmark
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: test
        path: questions.jsonl
---

# Telugu Panchangam Benchmark

145 hand-written questions about the Telugu Panchangam (పంచాంగం), the Hindu
almanac: Rahu Kalam, tithi, nakshatra, sunrise and other daily timings. They
are asked the way people ask them, in Telugu script, romanized Telugu
("repu rahukalam eppudu?"), English and a mix, with typos, questions inside a
longer sentence, and dates to work out.

It tests **tool calling**, not memory. The times come from an exact
astronomical engine, so a model is scored on whether it asks the engine the
right thing, writes the engine's result back correctly in the language of the
question, declines what the engine cannot answer, and leaves small talk alone.

| Language | Questions |
|---|---:|
| Romanized Telugu (`tl`) | 50 |
| Telugu script (`te`) | 42 |
| English (`en`) | 41 |
| Code-mixed (`mix`) | 12 |

| Category | n | Example |
|---|---:|---|
| paraphrase | 75 | ఇవాళ రాహుకాలం ఎన్ని గంటల నుండి? |
| typo | 12 | sunrize time tomorow |
| code_mixed | 12 | repu good time ఏది? |
| context | 10 | Ma intlo ivala satyanarayana vratam, panchangam cheppandi |
| date_math | 10 | What's the tithi on Christmas? |
| unknown_city | 6 | Ongole lo ivala rahukalam (the engine has no Ongole: decline) |
| unsupported | 10 | ugadi eppudu? (festivals are not in the engine: decline) |
| chat | 10 | Good evening! (no tool call) |

Every question is asked on the same day, **Sunday 20 December 2026**, with
Hyderabad as the default city. None of them was used to train the models below.

## Results

{results_table}

"All handled" counts a tool-call question as handled when its answer is
correct, a decline question when the model declines, and small talk when it
answers without the tool. The Gemma row is the LoRA adapter; the
[published merged model](https://huggingface.co/saikarthikabburi/telugu-panchangam-gemma4-e2b)
gets 132. Each row's answers are in `results/`.

## Files

| File | What |
|---|---|
| `questions.jsonl` | the questions, what each should get, and the engine's true results |
| `tool.json` | the tool: parameters, the 15 cities, the 21 fields, the date formats |
| `score.py` | the scorer, Python standard library only |
| `results/*.jsonl` | the answers of the models in the table, in the format `score.py` reads |

A question:

```json
{"id": "hw000", "lang": "te", "category": "paraphrase", "question": "ఇవాళ రాహుకాలం ఎన్ని గంటల నుండి?",
 "today": "2026-12-20", "default_city": "hyderabad",
 "system_prompt": "today: 2026-12-20 (Sunday). default city: hyderabad",
 "expected": "tool_call",
 "expected_call": {"date": "today", "city": "hyderabad", "fields": [["rahu_kalam"]], "resolved_date": "2026-12-20"},
 "references": [{"fields": ["rahu_kalam"],
                 "tool_result": "{\"date\":\"2026-12-20\",...,\"rahu_kalam\":[\"04:23 PM - 05:46 PM\"]}",
                 "reference_answer": "20 Dec 2026 (ఆదివారం) హైదరాబాద్‌లో రాహుకాలం 04:23 PM - 05:46 PM.",
                 "must_mention": [["04:23 PM"], ["05:46 PM"]]}]}
```

* `expected` is `tool_call`, `decline` or `no_call`.
* `expected_call.fields` lists the acceptable field sets. For "pooja
  cheyyadaniki manchi time edi?" `good_times`, `amrita_kalam` and
  `abhijit_muhurtham` are all right; 5 questions have more than one. There is
  one `references` entry per set.
* `tool_result` is what the engine returns for that call, exactly as the
  models saw it.
* `must_mention` is what a correct answer has to contain. Each inner list means
  "any one of these", such as a nakshatra's English or Telugu name.

## Evaluate a model

1. Give the model the tool in `tool.json`. To run real calls, install the
   engine from the [project](https://github.com/abburisaikarthik/telugu-panchangam-llm):
   `pip install "telugu-panchangam @ git+https://github.com/abburisaikarthik/telugu-panchangam-llm"`,
   then `telugu_llm.agent.tool.run(call, date(2026, 12, 20))` returns the
   result for any call.
2. Ask each question with the day set to 20 December 2026 and Hyderabad as the
   default city, for example with the `system_prompt` string.
3. Write one line per question to `predictions.jsonl`:
   `{"id": "hw000", "tool_call": "{\"date\":\"today\",\"city\":\"hyderabad\",\"fields\":[\"rahu_kalam\"]}", "answer": "..."}`.
   `tool_call` is the call as JSON text or an object, or `null` if the model
   made none. `answer` is the final reply.
4. Run `python score.py predictions.jsonl`.

## Scoring

* **Right tool call:** the date (any form that means the same day:
  `tomorrow`, `+1` and `2026-12-21` are equal), the city and the set of
  fields all match.
* **Correct answer:** the answer contains every true time and name
  (`must_mention`), and every time it writes appears in the true result, so
  nothing is made up. Only the final answer is judged, so a model without the
  tool is scored the same way.
* **Declined:** the answer says it cannot help ("sorry", "క్షమించండి",
  "matrame" and similar) and gives no time.
* **No tool for small talk:** no tool call, and no time in the answer.
* **Right language:** a Telugu question gets an answer mostly in Telugu
  script; a romanized or English question gets one with no Telugu script.
  Code-mixed questions are not scored for language.

The checks are string matches, so they are strict about the format of times
(`04:23 PM`) and lenient about the wording around them. `score.py` gives the
same score as the project's own evaluation on every saved answer.

## Add your model

Open a discussion or pull request on this dataset with your
`results/<model>.jsonl` and the numbers `score.py` prints.

## Limits

* The questions were written by one person, the author of the models above.
  Someone else would ask differently.
* It is small. The categories other than paraphrase have 6 to 12 questions, so
  one question moves them by 8 to 17 points.
* One day, 15 cities (13 in Andhra Pradesh and Telangana, plus Chennai and
  Bengaluru) and this engine's field names and date formats. The engine
  follows one tradition (amanta months, Lahiri ayanamsa); printed Panchangams
  can differ by a few minutes or in convention.
* Answers must copy times in the engine's format to be judged correct.

## Licence

The questions and the files here are released under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). The true results
were computed with the project's engine, which uses
[Swiss Ephemeris](https://www.astro.com/swisseph/).
