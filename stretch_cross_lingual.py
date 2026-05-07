"""
Cross-lingual embedding analysis for Lab 6A climate articles.

This script extracts mean-pooled bert-base-multilingual-cased embeddings for
matched English and Arabic climate texts, computes a 20x20 cosine-similarity
matrix, and writes a labeled SVG heatmap plus score tables under outputs/.

Setup:
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt

Run:
  python stretch_cross_lingual.py
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


DATA_PATH = Path("data/climate_articles.csv")
OUTPUT_DIR = Path("outputs")
MODEL_NAME = "bert-base-multilingual-cased"
MAX_LENGTH = 256
BATCH_SIZE = 4


@dataclass(frozen=True)
class TopicPair:
    topic: str
    en_id: int
    ar_id: int


TOPIC_PAIRS = [
    TopicPair("IPCC Sixth Assessment Report", 1, 79),
    TopicPair("COP28 fossil fuel transition", 2, 81),
    TopicPair("EU carbon border adjustment", 6, 84),
    TopicPair("NASA 2023 warmest year", 11, 86),
    TopicPair("Greenland ice sheet loss", 12, 87),
    TopicPair("NOAA atmospheric CO2", 16, 88),
    TopicPair("WMO sea-level rise", 18, 91),
    TopicPair("Dead Sea decline", 23, 94),
    TopicPair("Jordan water scarcity", 27, 96),
    TopicPair("Jordan solar power", 36, 103),
]


def load_paired_texts(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the configured 10 English and 10 Arabic same-topic climate texts."""
    df = pd.read_csv(path)
    required_columns = {"id", "text", "source", "language", "category"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    rows = []
    for pair_index, pair in enumerate(TOPIC_PAIRS, start=1):
        for language, text_id in (("en", pair.en_id), ("ar", pair.ar_id)):
            match = df[(df["id"] == text_id) & (df["language"] == language)]
            if match.empty:
                raise ValueError(f"Could not find {language} text id {text_id}")
            row = match.iloc[0].to_dict()
            row["pair_index"] = pair_index
            row["topic"] = pair.topic
            rows.append(row)

    sample = pd.DataFrame(rows)
    return pd.concat(
        [
            sample[sample["language"] == "en"],
            sample[sample["language"] == "ar"],
        ],
        ignore_index=True,
    )


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings over unmasked tokens."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_embeddings = last_hidden_state * mask
    summed_embeddings = masked_embeddings.sum(dim=1)
    token_counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed_embeddings / token_counts


def embed_texts(texts: Iterable[str]) -> np.ndarray:
    """Extract normalized multilingual BERT embeddings for the provided texts."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()

    embeddings = []
    text_list = list(texts)
    with torch.no_grad():
        for start in range(0, len(text_list), BATCH_SIZE):
            batch = text_list[start : start + BATCH_SIZE]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            outputs = model(**encoded)
            pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings.append(pooled.cpu().numpy())

    matrix = np.vstack(embeddings)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, a_min=1e-12, a_max=None)


def cosine_matrix(normalized_embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity for L2-normalized embeddings."""
    return normalized_embeddings @ normalized_embeddings.T


def short_text(text: str, limit: int = 40) -> str:
    normalized = " ".join(str(text).split())
    return normalized[:limit]


def display_label(row: pd.Series) -> str:
    return f"{row['language'].upper()} {row['id']}: {short_text(row['text'])}"


def interpolate_color(value: float, minimum: float, maximum: float) -> str:
    """Map a similarity value to a perceptual multi-stop heatmap color."""
    stops = [
        (0.0, (247, 252, 253)),
        (0.35, (128, 205, 193)),
        (0.70, (44, 127, 184)),
        (1.0, (37, 52, 148)),
    ]
    if maximum <= minimum:
        t = 1.0
    else:
        t = float((value - minimum) / (maximum - minimum))
    t = min(max(t, 0.0), 1.0)

    for (left_t, left_rgb), (right_t, right_rgb) in zip(stops, stops[1:]):
        if t <= right_t:
            local_t = (t - left_t) / (right_t - left_t)
            rgb = [
                round(left + (right - left) * local_t)
                for left, right in zip(left_rgb, right_rgb)
            ]
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    rgb = stops[-1][1]
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def score_text_color(value: float, minimum: float, maximum: float) -> str:
    threshold = minimum + (maximum - minimum) * 0.62
    return "#ffffff" if value > threshold else "#172033"


def write_svg_heatmap(
    matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str = "Multilingual BERT Climate Text Similarity",
) -> None:
    """Write a labeled 20x20 SVG heatmap without extra plotting dependencies."""
    cell = 42
    left_margin = 500
    top_margin = 480
    right_margin = 190
    bottom_margin = 95
    grid_size = cell * len(labels)
    width = left_margin + grid_size + right_margin
    height = top_margin + grid_size + bottom_margin
    minimum = float(matrix.min())
    maximum = float(matrix.max())
    language_split = len(TOPIC_PAIRS)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: Arial, sans-serif; }",
        ".title { font-size: 28px; font-weight: 700; fill: #172033; }",
        ".axis { font-size: 13px; fill: #172033; }",
        ".score { font-size: 11px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }",
        ".note { font-size: 13px; fill: #475569; }",
        ".group { font-size: 15px; font-weight: 700; fill: #334155; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left_margin}" y="38" class="title">{escape(title)}</text>',
        (
            f'<text x="{left_margin}" y="68" class="note">'
            "Gold outlines mark the configured same-topic English-Arabic pairs."
            "</text>"
        ),
    ]

    for i, label in enumerate(labels):
        x = left_margin + i * cell + cell / 2
        y = top_margin - 14
        parts.append(
            f'<text class="axis" x="{x}" y="{y}" transform="rotate(-45 {x} {y})">'
            f"{escape(label)}</text>"
        )

    for i, label in enumerate(labels):
        x = left_margin - 14
        y = top_margin + i * cell + cell / 2 + 4
        parts.append(
            f'<text class="axis" x="{x}" y="{y}" text-anchor="end">{escape(label)}</text>'
        )

    english_center = left_margin + (language_split * cell) / 2
    arabic_center = left_margin + language_split * cell + (language_split * cell) / 2
    parts.extend(
        [
            f'<text class="group" x="{english_center}" y="{top_margin - 255}" text-anchor="middle">English</text>',
            f'<text class="group" x="{arabic_center}" y="{top_margin - 255}" text-anchor="middle">Arabic</text>',
            (
                f'<text class="group" x="{left_margin - 455}" '
                f'y="{top_margin + (language_split * cell) / 2}" text-anchor="middle" '
                f'transform="rotate(-90 {left_margin - 455} {top_margin + (language_split * cell) / 2})">'
                "English</text>"
            ),
            (
                f'<text class="group" x="{left_margin - 455}" '
                f'y="{top_margin + language_split * cell + (language_split * cell) / 2}" '
                f'text-anchor="middle" transform="rotate(-90 {left_margin - 455} '
                f'{top_margin + language_split * cell + (language_split * cell) / 2})">'
                "Arabic</text>"
            ),
        ]
    )

    for row_index in range(len(labels)):
        for col_index in range(len(labels)):
            value = float(matrix[row_index, col_index])
            x = left_margin + col_index * cell
            y = top_margin + row_index * cell
            color = interpolate_color(value, minimum, maximum)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'fill="{color}" stroke="#dbe3ee" stroke-width="0.8"/>'
            )
            parts.append(
                f'<text class="score" x="{x + cell / 2}" y="{y + cell / 2}" '
                f'fill="{score_text_color(value, minimum, maximum)}">{value:.2f}</text>'
            )

    split_position = left_margin + language_split * cell
    parts.extend(
        [
            (
                f'<line x1="{split_position}" y1="{top_margin}" x2="{split_position}" '
                f'y2="{top_margin + grid_size}" stroke="#0f172a" stroke-width="3"/>'
            ),
            (
                f'<line x1="{left_margin}" y1="{top_margin + language_split * cell}" '
                f'x2="{left_margin + grid_size}" y2="{top_margin + language_split * cell}" '
                f'stroke="#0f172a" stroke-width="3"/>'
            ),
        ]
    )

    for index in range(language_split):
        for row_index, col_index in ((index, language_split + index), (language_split + index, index)):
            x = left_margin + col_index * cell + 2
            y = top_margin + row_index * cell + 2
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 4}" height="{cell - 4}" '
                'fill="none" stroke="#f59e0b" stroke-width="3"/>'
            )

    legend_x = left_margin + grid_size + 35
    legend_y = top_margin
    legend_height = 220
    for step in range(legend_height):
        value = maximum - (maximum - minimum) * (step / max(legend_height - 1, 1))
        color = interpolate_color(value, minimum, maximum)
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y + step}" width="18" height="1" fill="{color}"/>'
        )
    parts.extend(
        [
            f'<text class="note" x="{legend_x + 26}" y="{legend_y + 4}">{maximum:.2f}</text>',
            (
                f'<text class="note" x="{legend_x + 26}" '
                f'y="{legend_y + legend_height}">{minimum:.2f}</text>'
            ),
            f'<text class="note" x="{legend_x}" y="{legend_y + legend_height + 28}">Cosine</text>',
            "</svg>",
        ]
    )

    output_path.write_text("\n".join(parts), encoding="utf-8")


def write_cross_lingual_heatmap(
    matrix: np.ndarray,
    en_labels: list[str],
    ar_labels: list[str],
    output_path: Path,
) -> None:
    """Write a focused 10x10 English-Arabic similarity heatmap."""
    cell = 62
    left_margin = 500
    top_margin = 370
    right_margin = 190
    bottom_margin = 85
    grid_width = cell * len(ar_labels)
    grid_height = cell * len(en_labels)
    width = left_margin + grid_width + right_margin
    height = top_margin + grid_height + bottom_margin
    minimum = float(matrix.min())
    maximum = float(matrix.max())

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: Arial, sans-serif; }",
        ".title { font-size: 28px; font-weight: 700; fill: #172033; }",
        ".axis { font-size: 14px; fill: #172033; }",
        ".score { font-size: 14px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }",
        ".note { font-size: 13px; fill: #475569; }",
        ".group { font-size: 16px; font-weight: 700; fill: #334155; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left_margin}" y="38" class="title">English-Arabic Climate Similarity</text>',
        (
            f'<text x="{left_margin}" y="68" class="note">'
            "This focused view shows only cross-lingual pairs; gold outlines are same-topic pairs."
            "</text>"
        ),
        f'<text class="group" x="{left_margin + grid_width / 2}" y="{top_margin - 230}" text-anchor="middle">Arabic texts</text>',
        (
            f'<text class="group" x="{left_margin - 455}" y="{top_margin + grid_height / 2}" '
            f'text-anchor="middle" transform="rotate(-90 {left_margin - 455} {top_margin + grid_height / 2})">'
            "English texts</text>"
        ),
    ]

    for i, label in enumerate(ar_labels):
        x = left_margin + i * cell + cell / 2
        y = top_margin - 16
        parts.append(
            f'<text class="axis" x="{x}" y="{y}" transform="rotate(-45 {x} {y})">'
            f"{escape(label)}</text>"
        )

    for i, label in enumerate(en_labels):
        x = left_margin - 14
        y = top_margin + i * cell + cell / 2 + 5
        parts.append(
            f'<text class="axis" x="{x}" y="{y}" text-anchor="end">{escape(label)}</text>'
        )

    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = float(matrix[row_index, col_index])
            x = left_margin + col_index * cell
            y = top_margin + row_index * cell
            color = interpolate_color(value, minimum, maximum)
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
                f'fill="{color}" stroke="#dbe3ee" stroke-width="0.9"/>'
            )
            parts.append(
                f'<text class="score" x="{x + cell / 2}" y="{y + cell / 2}" '
                f'fill="{score_text_color(value, minimum, maximum)}">{value:.2f}</text>'
            )

    for index in range(min(matrix.shape)):
        x = left_margin + index * cell + 3
        y = top_margin + index * cell + 3
        parts.append(
            f'<rect x="{x}" y="{y}" width="{cell - 6}" height="{cell - 6}" '
            'fill="none" stroke="#f59e0b" stroke-width="4"/>'
        )

    legend_x = left_margin + grid_width + 35
    legend_y = top_margin
    legend_height = 240
    for step in range(legend_height):
        value = maximum - (maximum - minimum) * (step / max(legend_height - 1, 1))
        color = interpolate_color(value, minimum, maximum)
        parts.append(
            f'<rect x="{legend_x}" y="{legend_y + step}" width="22" height="1" fill="{color}"/>'
        )
    parts.extend(
        [
            f'<text class="note" x="{legend_x + 30}" y="{legend_y + 5}">{maximum:.2f}</text>',
            (
                f'<text class="note" x="{legend_x + 30}" '
                f'y="{legend_y + legend_height}">{minimum:.2f}</text>'
            ),
            f'<text class="note" x="{legend_x}" y="{legend_y + legend_height + 30}">Cosine</text>',
            "</svg>",
        ]
    )

    output_path.write_text("\n".join(parts), encoding="utf-8")


def upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    row_indexes, col_indexes = np.triu_indices(matrix.shape[0], k=1)
    return matrix[row_indexes, col_indexes]


def summarize_scores(sample: pd.DataFrame, matrix: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = [display_label(row) for _, row in sample.iterrows()]
    en_positions = list(range(len(TOPIC_PAIRS)))
    ar_positions = list(range(len(TOPIC_PAIRS), len(TOPIC_PAIRS) * 2))
    cross = matrix[np.ix_(en_positions, ar_positions)]
    en_within = matrix[np.ix_(en_positions, en_positions)]
    ar_within = matrix[np.ix_(ar_positions, ar_positions)]
    off_diag_mask = ~np.eye(len(TOPIC_PAIRS), dtype=bool)

    pair_rows = []
    for index, pair in enumerate(TOPIC_PAIRS):
        cross_scores = cross[index]
        ranked_ar_indexes = np.argsort(-cross_scores)
        rank = int(np.where(ranked_ar_indexes == index)[0][0] + 1)
        best_ar_index = int(ranked_ar_indexes[0])
        pair_rows.append(
            {
                "topic": pair.topic,
                "en_id": pair.en_id,
                "ar_id": pair.ar_id,
                "matched_cross_lingual_similarity": round(float(cross[index, index]), 4),
                "matched_ar_rank_for_english": rank,
                "best_ar_id_for_english": TOPIC_PAIRS[best_ar_index].ar_id,
                "best_ar_topic_for_english": TOPIC_PAIRS[best_ar_index].topic,
                "best_ar_similarity_for_english": round(float(cross_scores[best_ar_index]), 4),
            }
        )

    stats_rows = [
        {
            "comparison": "matched English-Arabic topic pairs",
            "count": len(TOPIC_PAIRS),
            "mean": round(float(np.diag(cross).mean()), 4),
            "median": round(float(np.median(np.diag(cross))), 4),
            "min": round(float(np.diag(cross).min()), 4),
            "max": round(float(np.diag(cross).max()), 4),
        },
        {
            "comparison": "different-topic English-Arabic pairs",
            "count": int(cross[off_diag_mask].size),
            "mean": round(float(cross[off_diag_mask].mean()), 4),
            "median": round(float(np.median(cross[off_diag_mask])), 4),
            "min": round(float(cross[off_diag_mask].min()), 4),
            "max": round(float(cross[off_diag_mask].max()), 4),
        },
        {
            "comparison": "random English-English pairs",
            "count": int(upper_triangle_values(en_within).size),
            "mean": round(float(upper_triangle_values(en_within).mean()), 4),
            "median": round(float(np.median(upper_triangle_values(en_within))), 4),
            "min": round(float(upper_triangle_values(en_within).min()), 4),
            "max": round(float(upper_triangle_values(en_within).max()), 4),
        },
        {
            "comparison": "random Arabic-Arabic pairs",
            "count": int(upper_triangle_values(ar_within).size),
            "mean": round(float(upper_triangle_values(ar_within).mean()), 4),
            "median": round(float(np.median(upper_triangle_values(ar_within))), 4),
            "min": round(float(upper_triangle_values(ar_within).min()), 4),
            "max": round(float(upper_triangle_values(ar_within).max()), 4),
        },
    ]

    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels).round(4)
    matrix_df.to_csv(OUTPUT_DIR / "cross_lingual_similarity_matrix.csv")
    return pd.DataFrame(pair_rows), pd.DataFrame(stats_rows)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    sample = load_paired_texts()
    embeddings = embed_texts(sample["text"])
    similarities = cosine_matrix(embeddings)
    labels = [display_label(row) for _, row in sample.iterrows()]

    sample.to_csv(OUTPUT_DIR / "cross_lingual_embedding_sample.csv", index=False)
    write_svg_heatmap(
        similarities,
        labels,
        OUTPUT_DIR / "cross_lingual_similarity_heatmap.svg",
    )
    write_cross_lingual_heatmap(
        similarities[: len(TOPIC_PAIRS), len(TOPIC_PAIRS) :],
        labels[: len(TOPIC_PAIRS)],
        labels[len(TOPIC_PAIRS) :],
        OUTPUT_DIR / "cross_lingual_en_ar_heatmap.svg",
    )
    pair_scores, summary_stats = summarize_scores(sample, similarities)
    pair_scores.to_csv(OUTPUT_DIR / "cross_lingual_pair_scores.csv", index=False)
    summary_stats.to_csv(OUTPUT_DIR / "cross_lingual_similarity_stats.csv", index=False)

    print(f"Model: {MODEL_NAME}")
    print(f"Sample: {len(sample)} texts ({sample['language'].value_counts().to_dict()})")
    print("\nSame-topic English-Arabic pair scores:")
    print(pair_scores.to_string(index=False))
    print("\nSimilarity comparison:")
    print(summary_stats.to_string(index=False))
    print(f"\nWrote outputs to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
