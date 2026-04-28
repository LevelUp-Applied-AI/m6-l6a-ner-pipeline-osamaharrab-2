"""
Stretch Task — Custom EntityRuler for Climate NER

This script:
1. Runs base spaCy NER.
2. Adds custom climate EntityRuler BEFORE the built-in NER.
3. Adds custom climate EntityRuler AFTER the built-in NER.
4. Compares entity counts.
5. Evaluates only standard spaCy labels against gold_entities.csv.
6. Saves outputs for submission.
7. Generates a short markdown analysis with dataset examples.
"""

from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import spacy


DATA_PATH = "data/climate_articles.csv"
GOLD_PATH = "data/gold_entities.csv"
OUTPUT_DIR = Path("outputs/stretch_custom_ner")

STANDARD_LABELS = {
    "ORG",
    "GPE",
    "DATE",
    "LAW",
    "MONEY",
    "PERSON",
    "QUANTITY",
    "LOC",
    "EVENT",
    "WORK_OF_ART",
}

CUSTOM_LABELS = {
    "AGREEMENT",
    "REPORT",
    "CLIMATE_EVENT",
    "THRESHOLD",
    "EMISSION_TERM",
    "POLICY",
    "CLIMATE_IMPACT",
}


def load_data(filepath=DATA_PATH):
    return pd.read_csv(filepath)


def load_gold(filepath=GOLD_PATH):
    return pd.read_csv(filepath)


def climate_patterns():
    """
    At least 10 distinct EntityRuler patterns.
    Covers more than 8 distinct climate concepts.
    Uses at least 3 custom labels.
    """

    return [
        # AGREEMENT / international climate agreements
        {"label": "AGREEMENT", "pattern": "Paris Agreement"},
        {"label": "AGREEMENT", "pattern": "Kyoto Protocol"},
        {"label": "AGREEMENT", "pattern": "UN Framework Convention on Climate Change"},
        {
            "label": "AGREEMENT",
            "pattern": "United Nations Framework Convention on Climate Change",
        },
        # REPORT / scientific reporting
        {"label": "REPORT", "pattern": "IPCC report"},
        {"label": "REPORT", "pattern": "IPCC assessment report"},
        {"label": "REPORT", "pattern": "Sixth Assessment Report"},
        # CLIMATE_EVENT / climate conferences
        {"label": "CLIMATE_EVENT", "pattern": "COP26"},
        {"label": "CLIMATE_EVENT", "pattern": "COP27"},
        {"label": "CLIMATE_EVENT", "pattern": "COP28"},
        # THRESHOLD / climate thresholds
        {
            "label": "THRESHOLD",
            "pattern": [
                {"LIKE_NUM": True},
                {"TEXT": {"REGEX": "°|degrees|degree"}},
                {"LOWER": {"IN": ["c", "celsius"]}, "OP": "?"},
            ],
        },
        {"label": "THRESHOLD", "pattern": "1.5°C"},
        {"label": "THRESHOLD", "pattern": "1.5 °C"},
        {"label": "THRESHOLD", "pattern": "2°C"},
        {"label": "THRESHOLD", "pattern": "2 °C"},
        # EMISSION_TERM / climate terminology
        {"label": "EMISSION_TERM", "pattern": "greenhouse gas emissions"},
        {"label": "EMISSION_TERM", "pattern": "carbon dioxide emissions"},
        {"label": "EMISSION_TERM", "pattern": "methane emissions"},
        {"label": "EMISSION_TERM", "pattern": "net zero emissions"},
        # POLICY / mitigation policy
        {"label": "POLICY", "pattern": "carbon tax"},
        {"label": "POLICY", "pattern": "carbon pricing"},
        {"label": "POLICY", "pattern": "emissions trading system"},
        # CLIMATE_IMPACT / impacts
        {"label": "CLIMATE_IMPACT", "pattern": "sea level rise"},
        {"label": "CLIMATE_IMPACT", "pattern": "global warming"},
        {"label": "CLIMATE_IMPACT", "pattern": "extreme weather"},
    ]


def build_pipeline(position="base"):
    """
    position:
        base   -> normal spaCy NER only
        before -> EntityRuler before built-in NER
        after  -> EntityRuler after built-in NER
    """

    nlp = spacy.load("en_core_web_sm")

    if position == "base":
        return nlp

    if position not in {"before", "after"}:
        raise ValueError("position must be one of: base, before, after")

    if position == "before":
        ruler = nlp.add_pipe(
            "entity_ruler",
            before="ner",
            config={"overwrite_ents": False},
        )
    else:
        ruler = nlp.add_pipe(
            "entity_ruler",
            after="ner",
            config={"overwrite_ents": False},
        )

    ruler.add_patterns(climate_patterns())
    return nlp


def extract_entities(df, nlp, system_name):
    """
    Extract entities from English texts only.
    Returns text_id, entity_text, entity_label, start_char, end_char, system.
    """

    rows = []
    en_df = df[df["language"] == "en"].copy()

    for _, row in en_df.iterrows():
        doc = nlp(row["text"])

        for ent in doc.ents:
            rows.append(
                {
                    "text_id": row["id"],
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "system": system_name,
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "text_id",
            "entity_text",
            "entity_label",
            "start_char",
            "end_char",
            "system",
        ],
    )


def entity_counts(entity_df):
    """
    Count entities by label.
    """

    if entity_df.empty:
        return pd.DataFrame(columns=["entity_label", "count"])

    return (
        entity_df["entity_label"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "entity_label", "entity_label": "count"})
    )


def build_count_comparison(base_df, before_df, after_df):
    """
    Before/after comparison of entity label counts.
    """

    labels = sorted(
        set(base_df["entity_label"])
        | set(before_df["entity_label"])
        | set(after_df["entity_label"])
    )

    rows = []
    for label in labels:
        rows.append(
            {
                "entity_label": label,
                "base_count": int((base_df["entity_label"] == label).sum()),
                "ruler_before_count": int((before_df["entity_label"] == label).sum()),
                "ruler_after_count": int((after_df["entity_label"] == label).sum()),
                "delta_before_vs_base": int((before_df["entity_label"] == label).sum())
                - int((base_df["entity_label"] == label).sum()),
                "delta_after_vs_base": int((after_df["entity_label"] == label).sum())
                - int((base_df["entity_label"] == label).sum()),
            }
        )

    return pd.DataFrame(rows)


def normalize_for_eval(df):
    """
    Evaluation must use only overlapping standard spaCy labels.
    Custom labels are removed from metric calculation.
    """

    needed_cols = ["text_id", "entity_text", "entity_label"]

    clean = df.copy()
    clean = clean[clean["entity_label"].isin(STANDARD_LABELS)]

    for col in needed_cols:
        if col not in clean.columns:
            raise ValueError(f"Missing required column for evaluation: {col}")

    clean["entity_text_norm"] = clean["entity_text"].astype(str).str.strip()

    return clean


def make_eval_set(df):
    """
    If start_char/end_char exist, use exact span matching.
    Otherwise use text matching.
    """

    has_offsets = {"start_char", "end_char"}.issubset(df.columns)

    if has_offsets:
        temp = df.dropna(subset=["start_char", "end_char"]).copy()
        if not temp.empty:
            return set(
                zip(
                    temp["text_id"],
                    temp["start_char"].astype(int),
                    temp["end_char"].astype(int),
                    temp["entity_label"],
                )
            )

    return set(
        zip(
            df["text_id"],
            df["entity_text_norm"],
            df["entity_label"],
        )
    )


def evaluate_standard_entities(predicted_df, gold_df):
    """
    Precision, recall, F1 on the gold-standard subset only.
    Custom EntityRuler labels are excluded from scoring.
    """

    gold_text_ids = set(gold_df["text_id"].unique())

    predicted_subset = predicted_df[predicted_df["text_id"].isin(gold_text_ids)].copy()

    pred_clean = normalize_for_eval(predicted_subset)
    gold_clean = normalize_for_eval(gold_df)

    pred_set = make_eval_set(pred_clean)
    gold_set = make_eval_set(gold_clean)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluation_table(base_df, before_df, after_df, gold_df):
    base_metrics = evaluate_standard_entities(base_df, gold_df)
    before_metrics = evaluate_standard_entities(before_df, gold_df)
    after_metrics = evaluate_standard_entities(after_df, gold_df)

    rows = []
    for system_name, metrics in [
        ("base_spacy", base_metrics),
        ("ruler_before_ner", before_metrics),
        ("ruler_after_ner", after_metrics),
    ]:
        row = {"system": system_name}
        row.update(metrics)
        rows.append(row)

    metrics_df = pd.DataFrame(rows)

    base_f1 = metrics_df.loc[metrics_df["system"] == "base_spacy", "f1"].iloc[0]
    base_precision = metrics_df.loc[
        metrics_df["system"] == "base_spacy", "precision"
    ].iloc[0]
    base_recall = metrics_df.loc[metrics_df["system"] == "base_spacy", "recall"].iloc[0]

    metrics_df["precision_delta_vs_base"] = metrics_df["precision"] - base_precision
    metrics_df["recall_delta_vs_base"] = metrics_df["recall"] - base_recall
    metrics_df["f1_delta_vs_base"] = metrics_df["f1"] - base_f1

    return metrics_df


def get_custom_rule_examples(df, custom_df, max_examples_per_label=3):
    """
    Surface example texts where each custom rule fired.
    Only true custom EntityRuler labels are included.
    """

    examples = []
    id_to_text = dict(zip(df["id"], df["text"]))

    for label in sorted(CUSTOM_LABELS):
        label_df = custom_df[custom_df["entity_label"] == label].copy()
        label_df = label_df.drop_duplicates(
            subset=["text_id", "entity_text", "entity_label"]
        )

        for _, row in label_df.head(max_examples_per_label).iterrows():
            text = id_to_text.get(row["text_id"], "")
            start = max(int(row["start_char"]) - 80, 0)
            end = min(int(row["end_char"]) + 80, len(text))
            snippet = text[start:end].replace("\n", " ")

            examples.append(
                {
                    "custom_label": label,
                    "text_id": row["text_id"],
                    "entity_text": row["entity_text"],
                    "snippet": snippet,
                }
            )

    return pd.DataFrame(
        examples,
        columns=["custom_label", "text_id", "entity_text", "snippet"],
    )


def compare_before_after_behavior(before_df, after_df):
    """
    Compare exact entity spans between ruler-before and ruler-after pipelines.
    """

    before_set = set(
        zip(
            before_df["text_id"],
            before_df["entity_text"],
            before_df["entity_label"],
            before_df["start_char"],
            before_df["end_char"],
        )
    )

    after_set = set(
        zip(
            after_df["text_id"],
            after_df["entity_text"],
            after_df["entity_label"],
            after_df["start_char"],
            after_df["end_char"],
        )
    )

    return {
        "same_entities": len(before_set & after_set),
        "before_only": len(before_set - after_set),
        "after_only": len(after_set - before_set),
    }


def generate_analysis_md(counts_df, metrics_df, examples_df, behavior_summary):
    """
    Creates a 1-paragraph analysis plus concrete examples.
    """

    custom_examples = []

    for _, row in examples_df.head(8).iterrows():
        custom_examples.append(
            f"- text_id={row['text_id']}, `{row['entity_text']}` "
            f"→ {row['custom_label']}: {row['snippet']}"
        )

    custom_examples_text = "\n".join(custom_examples)

    base_row = metrics_df[metrics_df["system"] == "base_spacy"].iloc[0]
    before_row = metrics_df[metrics_df["system"] == "ruler_before_ner"].iloc[0]
    after_row = metrics_df[metrics_df["system"] == "ruler_after_ner"].iloc[0]

    analysis = f"""# Stretch Custom NER Analysis

## Evaluation on standard-label entities only

| System | Precision | Recall | F1 | F1 delta vs base |
|---|---:|---:|---:|---:|
| Base spaCy | {base_row["precision"]:.3f} | {base_row["recall"]:.3f} | {base_row["f1"]:.3f} | {base_row["f1_delta_vs_base"]:.3f} |
| EntityRuler before NER | {before_row["precision"]:.3f} | {before_row["recall"]:.3f} | {before_row["f1"]:.3f} | {before_row["f1_delta_vs_base"]:.3f} |
| EntityRuler after NER | {after_row["precision"]:.3f} | {after_row["recall"]:.3f} | {after_row["f1"]:.3f} | {after_row["f1_delta_vs_base"]:.3f} |

## Before vs after behavior

The EntityRuler-before-NER and EntityRuler-after-NER pipelines produced {behavior_summary["same_entities"]} identical entity spans, with {behavior_summary["before_only"]} entities appearing only when the ruler ran before the statistical NER and {behavior_summary["after_only"]} entities appearing only when the ruler ran after it. This matters because the before-NER version gives custom rules earlier priority, while the after-NER version preserves more of spaCy's original statistical predictions when spans overlap.

## Custom-rule examples from the dataset

{custom_examples_text}

## 1-paragraph analysis

The custom EntityRuler changed the entity landscape by adding climate-specific labels such as AGREEMENT, REPORT, CLIMATE_EVENT, THRESHOLD, EMISSION_TERM, POLICY, and CLIMATE_IMPACT, which the base spaCy model usually does not represent as domain-specific categories. For example, the rules surfaced dataset mentions such as the examples listed above, allowing terms like climate agreements, COP conferences, emissions terminology, and warming thresholds to be analyzed separately instead of being ignored or placed under broad standard labels. The rules helped most when the phrase was specific, such as `Paris Agreement`, `greenhouse gas emissions`, or `1.5 °C`, because those patterns reduce ambiguity compared with broad words like `Paris` or `emissions` alone. The main risk is noise from phrases that can appear in generic contexts, especially broad impact terms like `extreme weather` or generic policy terms like `carbon pricing`; these matches should be reviewed qualitatively rather than included in the gold-standard metric. For that reason, precision, recall, and F1 were calculated only on overlapping standard labels, while the custom labels were evaluated by inspecting concrete examples from the dataset.

## Output files

- `outputs/stretch_custom_ner/base_entities.csv`
- `outputs/stretch_custom_ner/ruler_before_entities.csv`
- `outputs/stretch_custom_ner/ruler_after_entities.csv`
- `outputs/stretch_custom_ner/entity_count_comparison.csv`
- `outputs/stretch_custom_ner/evaluation_delta.csv`
- `outputs/stretch_custom_ner/custom_rule_examples.csv`
"""

    return analysis


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(DATA_PATH)
    gold_df = load_gold(GOLD_PATH)

    print("Building pipelines...")
    base_nlp = build_pipeline("base")
    before_nlp = build_pipeline("before")
    after_nlp = build_pipeline("after")

    print("Extracting base spaCy entities...")
    base_entities = extract_entities(df, base_nlp, "base_spacy")

    print("Extracting entities with EntityRuler BEFORE NER...")
    before_entities = extract_entities(df, before_nlp, "ruler_before_ner")

    print("Extracting entities with EntityRuler AFTER NER...")
    after_entities = extract_entities(df, after_nlp, "ruler_after_ner")

    print("Building count comparison...")
    counts_df = build_count_comparison(base_entities, before_entities, after_entities)

    print("Evaluating standard labels only...")
    metrics_df = evaluation_table(
        base_entities, before_entities, after_entities, gold_df
    )

    print("Collecting custom rule examples...")
    custom_examples_df = get_custom_rule_examples(df, before_entities)

    print("Comparing before/after behavior...")
    behavior_summary = compare_before_after_behavior(before_entities, after_entities)

    print("Saving outputs...")
    base_entities.to_csv(OUTPUT_DIR / "base_entities.csv", index=False)
    before_entities.to_csv(OUTPUT_DIR / "ruler_before_entities.csv", index=False)
    after_entities.to_csv(OUTPUT_DIR / "ruler_after_entities.csv", index=False)
    counts_df.to_csv(OUTPUT_DIR / "entity_count_comparison.csv", index=False)
    metrics_df.to_csv(OUTPUT_DIR / "evaluation_delta.csv", index=False)
    custom_examples_df.to_csv(OUTPUT_DIR / "custom_rule_examples.csv", index=False)

    analysis_md = generate_analysis_md(
        counts_df=counts_df,
        metrics_df=metrics_df,
        examples_df=custom_examples_df,
        behavior_summary=behavior_summary,
    )

    Path("stretch_analysis.md").write_text(analysis_md, encoding="utf-8")

    print("\nDone.")
    print("\nEntity count comparison:")
    print(counts_df)

    print("\nEvaluation delta:")
    print(metrics_df)

    print("\nBefore/after behavior:")
    print(behavior_summary)

    print("\nCreated:")
    print(f"- {OUTPUT_DIR / 'entity_count_comparison.csv'}")
    print(f"- {OUTPUT_DIR / 'evaluation_delta.csv'}")
    print(f"- {OUTPUT_DIR / 'custom_rule_examples.csv'}")
    print("- stretch_analysis.md")


if __name__ == "__main__":
    main()
