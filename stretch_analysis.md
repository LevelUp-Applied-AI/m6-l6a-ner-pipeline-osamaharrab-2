# Stretch Custom NER Analysis

## Evaluation on standard-label entities only

| System | Precision | Recall | F1 | F1 delta vs base |
|---|---:|---:|---:|---:|
| Base spaCy | 0.176 | 0.174 | 0.175 | 0.000 |
| EntityRuler before NER | 0.190 | 0.174 | 0.182 | 0.007 |
| EntityRuler after NER | 0.176 | 0.174 | 0.175 | 0.000 |

## Before vs after behavior

The EntityRuler-before-NER and EntityRuler-after-NER pipelines produced 1185 identical entity spans, with 41 entities appearing only when the ruler ran before the statistical NER and 37 entities appearing only when the ruler ran after it. This matters because the before-NER version gives custom rules earlier priority, while the after-NER version preserves more of spaCy's original statistical predictions when spans overlap.

## Custom-rule examples from the dataset

- text_id=5, `Paris Agreement` → AGREEMENT:  emphasizing that current nationally determined contributions fall short of the Paris Agreement targets. He called for enhanced ambition in the next round of NDCs due by Febru
- text_id=7, `Paris Agreement` → AGREEMENT: arbonization and the scale of climate finance required to meet the goals of the Paris Agreement.
- text_id=10, `Paris Agreement` → AGREEMENT: al talks produced a joint statement reaffirming both nations' commitment to the Paris Agreement and announcing cooperative efforts on methane reduction, deforestation, and cle
- text_id=2, `COP28` → CLIMATE_EVENT: At COP28 in Dubai, over 190 nations agreed to transition away from fossil fuels in energ
- text_id=10, `COP28` → CLIMATE_EVENT: d clean energy deployment. The statement was seen as a positive signal ahead of COP28.
- text_id=47, `COP26` → CLIMATE_EVENT:  by 45% from 2005 levels. Prime Minister Narendra Modi announced the targets at COP26 in Glasgow in November 2021, alongside a net-zero target of 2070.
- text_id=3, `extreme weather` → CLIMATE_IMPACT: ate finance must reach the communities most affected by rising temperatures and extreme weather events.
- text_id=12, `sea level rise` → CLIMATE_IMPACT: e mass loss, which contributes approximately 0.7 millimeters per year to global sea level rise. The rate of loss has accelerated since 2010.

## 1-paragraph analysis

The custom EntityRuler changed the entity landscape by adding climate-specific labels such as AGREEMENT, REPORT, CLIMATE_EVENT, THRESHOLD, EMISSION_TERM, POLICY, and CLIMATE_IMPACT, which the base spaCy model usually does not represent as domain-specific categories. For example, the rules surfaced dataset mentions such as the examples listed above, allowing terms like climate agreements, COP conferences, emissions terminology, and warming thresholds to be analyzed separately instead of being ignored or placed under broad standard labels. The rules helped most when the phrase was specific, such as `Paris Agreement`, `greenhouse gas emissions`, or `1.5 °C`, because those patterns reduce ambiguity compared with broad words like `Paris` or `emissions` alone. The main risk is noise from phrases that can appear in generic contexts, especially broad impact terms like `extreme weather` or generic policy terms like `carbon pricing`; these matches should be reviewed qualitatively rather than included in the gold-standard metric. For that reason, precision, recall, and F1 were calculated only on overlapping standard labels, while the custom labels were evaluated by inspecting concrete examples from the dataset.

## Output files

- `outputs/stretch_custom_ner/base_entities.csv`
- `outputs/stretch_custom_ner/ruler_before_entities.csv`
- `outputs/stretch_custom_ner/ruler_after_entities.csv`
- `outputs/stretch_custom_ner/entity_count_comparison.csv`
- `outputs/stretch_custom_ner/evaluation_delta.csv`
- `outputs/stretch_custom_ner/custom_rule_examples.csv`
