# Lab 6A — NER Pipeline

Module 6 Week A lab for AI.SPIRE Applied AI & ML Systems.

Build and compare Named Entity Recognition (NER) pipelines using spaCy and Hugging Face on climate-related text data.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The Hugging Face NER pipeline runs on PyTorch; we install the CPU wheel explicitly so the download stays small. `requirements.txt` intentionally omits `torch`. The spaCy model download is ~12 MB. The first run of the HF NER model will download ~250 MB of model weights — this is a one-time download.

## Tasks

Complete the seven functions in `ner_pipeline.py`:
1. `load_data(filepath)` — Load the climate articles dataset
2. `explore_data(df)` — Return a summary dict (shape, language/category counts, text length stats)
3. `preprocess_text(text, nlp)` — NFC-normalize and return lowercased lemmas using the injected spaCy pipeline
4. `extract_spacy_entities(df, nlp)` — Extract entities using spaCy NER
5. `extract_hf_entities(df, ner_pipeline)` — Extract entities using Hugging Face NER (merge `##` subwords and strip `B-`/`I-` IOB prefix)
6. `compare_ner_outputs(spacy_df, hf_df)` — Entity counts per system plus `both`/`spacy_only`/`hf_only` overlap sets
7. `evaluate_ner(predicted_df, gold_df)` — Compute entity-level precision, recall, F1

## Stretch: Cross-Lingual Embeddings

This repo also includes a cross-lingual climate embedding analysis for English and Arabic texts in `data/climate_articles.csv`. The script uses `bert-base-multilingual-cased` from Hugging Face, mean-pools the last hidden states, computes cosine similarities for 10 matched English/Arabic climate topics, and writes labeled heatmaps and score tables under `outputs/`.

Run:

```bash
python stretch_cross_lingual.py
```

The first run downloads `bert-base-multilingual-cased`, which is roughly 680 MB. The selected paired topics include IPCC, COP28, EU carbon border adjustment, NASA warmest-year reporting, Greenland ice loss, NOAA CO2, WMO sea-level rise, Dead Sea decline, Jordan water scarcity, and Jordan solar power.

Key outputs:

- `outputs/cross_lingual_similarity_heatmap.svg` — full 20x20 English/Arabic similarity heatmap
- `outputs/cross_lingual_en_ar_heatmap.svg` — focused 10x10 English-Arabic heatmap
- `outputs/cross_lingual_similarity_matrix.csv` — full cosine similarity matrix
- `outputs/cross_lingual_pair_scores.csv` — same-topic pair scores and ranks
- `outputs/cross_lingual_similarity_stats.csv` — matched vs. random cross-language and within-language summary stats
- `stretch_analysis.md` — two-paragraph deployment analysis for bilingual MENA NLP tools

Result summary: same-topic English-Arabic pairs averaged `0.6931` cosine similarity, higher than different-topic English-Arabic pairs at `0.5990`, but lower than random English-English pairs at `0.7238` and random Arabic-Arabic pairs at `0.8058`.

## Submission

1. Create a branch: `lab-6a-ner-pipeline`
2. Complete `ner_pipeline.py`
3. Open a PR to `main`
4. Paste your PR URL into TalentLMS → Module 6 Week A → Lab 6A

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
