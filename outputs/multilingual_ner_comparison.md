# Multilingual NER Comparison Table

Label policy: this comparison keeps each multilingual model's native labels. spaCy `xx_ent_wiki_sm` emits `PER`, `LOC`, `ORG`, and `MISC`; `Davlan/xlm-roberta-base-wikiann-ner` emits WikiAnn-style `PER`, `LOC`, and `ORG` labels after removing IOB prefixes. Arabic has no gold annotations in this lab, so Arabic quality is evaluated qualitatively.

| language | model | texts | words | total_entities | entities_per_100_words | no_entities_texts | no_entities_rate | entity_counts_by_type | example_entities |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | spaCy xx_ent_wiki_sm | 20 | 1221 | 93 | 7.62 | 0 | 0.0 | LOC: 27, MISC: 15, ORG: 39, PER: 12 | IPCC (MISC); Sixth Assessment Report (MISC); Celsius (PER) |
| en | HF Davlan/xlm-roberta-base-wikiann-ner | 20 | 1221 | 93 | 7.62 | 0 | 0.0 | LOC: 28, ORG: 55, PER: 10 | Antonio Guterres (PER); COP (ORG); Dubai (LOC) |
| ar | spaCy xx_ent_wiki_sm | 20 | 930 | 20 | 2.15 | 5 | 0.25 | LOC: 2, MISC: 7, ORG: 2, PER: 9 | وأكد التقرير (PER); وقّع الأردن (MISC); وأكد وزير (PER) |
| ar | HF Davlan/xlm-roberta-base-wikiann-ner | 20 | 930 | 64 | 6.88 | 0 | 0.0 | LOC: 29, ORG: 33, PER: 2 | الهيئة الحكومية الدولية المعنية بتغير المناخ (ORG); الأردن (LOC); البنك الدولي (ORG) |
