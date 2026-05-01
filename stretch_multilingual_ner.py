"""
Multilingual NER stretch analysis for Lab 6A.

Runs multilingual spaCy and Hugging Face NER models on English and Arabic
climate articles, then writes comparison artifacts under outputs/.

Setup:
  python -m spacy download xx_ent_wiki_sm
  pip install transformers torch

Run:
  python stretch_multilingual_ner.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import spacy
from transformers import pipeline


DATA_PATH = Path("data/climate_articles.csv")
OUTPUT_DIR = Path("outputs")
TEXTS_PER_LANGUAGE = 20
SPACY_MODEL = "xx_ent_wiki_sm"
HF_MODEL = "Davlan/xlm-roberta-base-wikiann-ner"


def load_balanced_sample(
    path: Path = DATA_PATH,
    texts_per_language: int = TEXTS_PER_LANGUAGE,
) -> pd.DataFrame:
    """Load the first N English and Arabic climate articles."""
    df = pd.read_csv(path)
    required_columns = {"id", "text", "language"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    samples = []
    for language in ("en", "ar"):
        language_df = df[df["language"] == language].head(texts_per_language)
        if len(language_df) < texts_per_language:
            raise ValueError(
                f"Need {texts_per_language} {language} texts, found {len(language_df)}"
            )
        samples.append(language_df)
    return pd.concat(samples, ignore_index=True)


def count_words(text: str) -> int:
    """Whitespace word count used consistently for English and Arabic density."""
    return len(str(text).split())


def clean_hf_label(label: str) -> str:
    """Normalize Hugging Face IOB labels while preserving the native schema."""
    if "-" in label:
        return label.split("-", 1)[1]
    return label


def extract_spacy_entities(df: pd.DataFrame, nlp) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        doc = nlp(row.text)
        for ent in doc.ents:
            rows.append(
                {
                    "text_id": row.id,
                    "language": row.language,
                    "model": "spaCy xx_ent_wiki_sm",
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                }
            )
    return pd.DataFrame(rows)


def extract_hf_entities(df: pd.DataFrame, ner_pipeline) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        for ent in ner_pipeline(row.text):
            rows.append(
                {
                    "text_id": row.id,
                    "language": row.language,
                    "model": f"HF {HF_MODEL}",
                    "entity_text": ent["word"],
                    "entity_label": clean_hf_label(ent["entity_group"]),
                    "start_char": ent["start"],
                    "end_char": ent["end"],
                }
            )
    return pd.DataFrame(rows)


def examples_for_group(group: pd.DataFrame, limit: int = 3) -> str:
    examples = []
    seen = set()
    for row in group.itertuples(index=False):
        key = (row.entity_text, row.entity_label)
        if key in seen:
            continue
        seen.add(key)
        examples.append(f"{row.entity_text} ({row.entity_label})")
        if len(examples) == limit:
            break
    return "; ".join(examples) if examples else "None"


def format_counts(counts: Counter) -> str:
    if not counts:
        return "None"
    return ", ".join(f"{label}: {count}" for label, count in sorted(counts.items()))


def summarize_entities(sample_df: pd.DataFrame, entities_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for language in ("en", "ar"):
        language_sample = sample_df[sample_df["language"] == language]
        total_words = int(language_sample["text"].map(count_words).sum())
        text_ids = set(language_sample["id"])

        for model in ("spaCy xx_ent_wiki_sm", f"HF {HF_MODEL}"):
            group = entities_df[
                (entities_df["language"] == language) & (entities_df["model"] == model)
            ]
            entity_text_ids = set(group["text_id"]) if not group.empty else set()
            no_entity_count = len(text_ids.difference(entity_text_ids))
            total_entities = int(len(group))
            density = round((total_entities / total_words) * 100, 2) if total_words else 0.0
            rows.append(
                {
                    "language": language,
                    "model": model,
                    "texts": len(language_sample),
                    "words": total_words,
                    "total_entities": total_entities,
                    "entities_per_100_words": density,
                    "no_entities_texts": no_entity_count,
                    "no_entities_rate": round(no_entity_count / len(language_sample), 2),
                    "entity_counts_by_type": format_counts(Counter(group["entity_label"])),
                    "example_entities": examples_for_group(group),
                }
            )
    return pd.DataFrame(rows)


def write_markdown_table(summary_df: pd.DataFrame, output_path: Path) -> None:
    label_note = (
        "Label policy: this comparison keeps each multilingual model's native labels. "
        "spaCy `xx_ent_wiki_sm` emits `PER`, `LOC`, `ORG`, and `MISC`; "
        f"`{HF_MODEL}` emits WikiAnn-style `PER`, `LOC`, and `ORG` labels after "
        "removing IOB prefixes. Arabic has no gold annotations in this lab, so Arabic "
        "quality is evaluated qualitatively."
    )

    columns = list(summary_df.columns)
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    table_rows = []
    for row in summary_df.itertuples(index=False):
        values = [str(value).replace("|", "\\|") for value in row]
        table_rows.append("| " + " | ".join(values) + " |")

    output_path.write_text(
        "\n".join(
            [
                "# Multilingual NER Comparison Table",
                "",
                label_note,
                "",
                header,
                divider,
                *table_rows,
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_sample_outputs(entities_df: pd.DataFrame, output_path: Path) -> None:
    sections = ["# Sample Multilingual NER Outputs", ""]
    for language in ("en", "ar"):
        for model in ("spaCy xx_ent_wiki_sm", f"HF {HF_MODEL}"):
            group = entities_df[
                (entities_df["language"] == language) & (entities_df["model"] == model)
            ].head(12)
            sections.extend([f"## {language} - {model}", ""])
            if group.empty:
                sections.extend(["No entities found in the selected sample.", ""])
                continue
            for row in group.itertuples(index=False):
                sections.append(f"- Text {row.text_id}: {row.entity_text} ({row.entity_label})")
            sections.append("")
    output_path.write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    sample_df = load_balanced_sample()

    print(f"Loaded {len(sample_df)} texts: {sample_df['language'].value_counts().to_dict()}")
    print(f"Loading spaCy model: {SPACY_MODEL}")
    spacy_nlp = spacy.load(SPACY_MODEL)

    print(f"Loading Hugging Face model: {HF_MODEL}")
    hf_ner = pipeline(
        "token-classification",
        model=HF_MODEL,
        aggregation_strategy="simple",
    )

    spacy_entities = extract_spacy_entities(sample_df, spacy_nlp)
    hf_entities = extract_hf_entities(sample_df, hf_ner)
    entities_df = pd.concat([spacy_entities, hf_entities], ignore_index=True)
    summary_df = summarize_entities(sample_df, entities_df)

    sample_df.to_csv(OUTPUT_DIR / "multilingual_ner_sample.csv", index=False)
    entities_df.to_csv(OUTPUT_DIR / "multilingual_ner_entities.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "multilingual_ner_comparison.csv", index=False)
    write_markdown_table(summary_df, OUTPUT_DIR / "multilingual_ner_comparison.md")
    write_sample_outputs(entities_df, OUTPUT_DIR / "multilingual_ner_samples.md")

    print("\nComparison summary:")
    print(summary_df.to_string(index=False))
    print(f"\nWrote outputs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
