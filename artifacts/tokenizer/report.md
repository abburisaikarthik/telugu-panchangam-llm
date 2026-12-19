# Tokenizer evaluation

Tokens per word on held-out text (lower is better).

- Tenglish text: machine-romanized Telugu (Sangraha synthetic, validation split).
- Tenglish words: human romanizations of single words (Aksharantar test split).
- Panchangam: engine output in Telugu, English and JSON.

| Tokenizer | Vocab | Telugu | English | Tenglish text | Tenglish words | Panchangam |
|---|---:|---:|---:|---:|---:|---:|
| ours 8k | 8,192 | 2.25 | 2.22 | 3.14 | 4.09 | 4.86 |
| ours 16k | 16,384 | 2.01 | 1.95 | 2.68 | 3.63 | 4.64 |
| ours 32k | 32,768 | 1.82 | 1.74 | 2.28 | 3.22 | 4.53 |
| GPT-2 | 50,257 | 20.62 | 1.37 | 3.44 | 3.99 | 7.07 |
| GPT-4 | 100,277 | 13.29 | 1.39 | 3.22 | 3.73 | 5.93 |
| GPT-4o | 200,019 | 3.30 | 1.37 | 2.91 | 3.34 | 4.33 |

## Round trip

- ours 8k: 0 of 5000 Telugu paragraphs changed by encode -> decode
- ours 16k: 0 of 5000 Telugu paragraphs changed by encode -> decode
- ours 32k: 0 of 5000 Telugu paragraphs changed by encode -> decode

## Examples

`రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?`

- **ours 8k** (8): ర · ేపు ·  హైదరాబాద · ్‌లో ·  రాహ · ుకాలం ·  ఎప్పుడు · ?
- **ours 16k** (7): ర · ేపు ·  హైదరాబాద · ్‌లో ·  రాహుకాలం ·  ఎప్పుడు · ?
- **ours 32k** (7): ర · ేపు ·  హైదరాబాద · ్‌లో ·  రాహుకాలం ·  ఎప్పుడు · ?
- **GPT-2** (96): � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · ?
- **GPT-4** (62): � · � · � · � · � · � · � · � ·  � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · ‌ · � · � · � · � ·  � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·  � · � · � · � · � · � · � · � · � · � · � · � · � · � · ?
- **GPT-4o** (13): ర · ేప · ు ·  హైదరాబాద్ · ‌లో ·  ర · ాహ · ుక · ాల · ం ·  ఎ · ప్పుడు · ?

`ఈరోజు తిథి ఏకాదశి, నక్షత్రం అశ్విని.`

- **ours 8k** (13): ఈ · రోజు ·  త · ిథి ·  ఏక · ాద · శి · , ·  నక్ష · త్రం ·  అశ్వ · ిని · .
- **ours 16k** (12): ఈ · రోజు ·  త · ిథి ·  ఏక · ాదశి · , ·  నక్ష · త్రం ·  అశ్వ · ిని · .
- **ours 32k** (9): ఈరోజు ·  త · ిథి ·  ఏకాదశి · , ·  నక్షత్రం ·  అశ్వ · ిని · .
- **GPT-2** (96): � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · , ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·   · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · .
- **GPT-4** (62): � · � · � · � · � · � · � · � · � · � ·  � · � · � · � · � · � · � · � ·  � · � · � · � · � · � · � · � · � · � · � · � · , ·  � · � · � · � · � · � · � · � · � · � · � · � · � · � · � · � ·  � · � · � · � · � · � · � · � · � · � · � · � · � · � · .
- **GPT-4o** (22): ఈ · రోజ · ు ·  త · ి� · � · ి ·  ఏ · క · ాద · శ · ి · , ·  న · క్ష · త్ర · ం ·  అ · శ · ్వ · ిని · .

`repu rahukalam entha?`

- **ours 8k** (10): r · ep · u ·  r · ah · uk · alam ·  en · tha · ?
- **ours 16k** (9): r · ep · u ·  rah · uk · alam ·  en · tha · ?
- **ours 32k** (8): rep · u ·  rah · uk · alam ·  en · tha · ?
- **GPT-2** (9): rep · u ·  r · ah · uk · alam ·  ent · ha · ?
- **GPT-4** (9): re · pu ·  r · ah · uk · alam ·  ent · ha · ?
- **GPT-4o** (8): re · pu ·  rah · uk · alam ·  ent · ha · ?

`ee roju tithi enti? nakshatram cheppandi`

- **ours 8k** (13): ee ·  ro · ju ·  t · ithi ·  ent · i · ? ·  n · akshat · ram ·  chepp · andi
- **ours 16k** (12): ee ·  ro · ju ·  t · ithi ·  ent · i · ? ·  n · akshatram ·  chepp · andi
- **ours 32k** (12): ee ·  ro · ju ·  t · ithi ·  ent · i · ? ·  n · akshatram ·  chepp · andi
- **GPT-2** (17): ee ·  ro · ju ·  t · ith · i ·  ent · i · ? ·  n · ak · sh · at · ram ·  che · pp · andi
- **GPT-4** (16): ee ·  ro · ju ·  t · ith · i ·  ent · i · ? ·  nak · sh · at · ram ·  che · pp · andi
- **GPT-4o** (14): ee ·  ro · ju ·  t · ithi ·  enti · ? ·  nak · sh · at · ram ·  che · pp · andi

`Rahu Kalam today is 09:27 AM - 10:50 AM.`

- **ours 8k** (20): R · ahu ·  Kalam ·  to · day ·  is ·  0 · 9 · : · 2 · 7 ·  AM ·  - ·  1 · 0 · : · 5 · 0 ·  AM · .
- **ours 16k** (18): Rahu ·  Kalam ·  today ·  is ·  0 · 9 · : · 2 · 7 ·  AM ·  - ·  1 · 0 · : · 5 · 0 ·  AM · .
- **ours 32k** (18): Rahu ·  Kalam ·  today ·  is ·  0 · 9 · : · 2 · 7 ·  AM ·  - ·  1 · 0 · : · 5 · 0 ·  AM · .
- **GPT-2** (16): R · ahu ·  Kal · am ·  today ·  is ·  09 · : · 27 ·  AM ·  - ·  10 · : · 50 ·  AM · .
- **GPT-4** (18): R · ahu ·  K · alam ·  today ·  is ·   · 09 · : · 27 ·  AM ·  - ·   · 10 · : · 50 ·  AM · .
- **GPT-4o** (17): R · ahu ·  Kalam ·  today ·  is ·   · 09 · : · 27 ·  AM ·  - ·   · 10 · : · 50 ·  AM · .

## Embedding cost

Parameters in the token embedding table (vocab x width).

| Vocab | width 512 | width 768 |
|---:|---:|---:|
| 8,192 | 4.2M | 6.3M |
| 16,384 | 8.4M | 12.6M |
| 32,768 | 16.8M | 25.2M |
