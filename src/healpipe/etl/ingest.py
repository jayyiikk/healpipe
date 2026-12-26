from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

YELP_TEST_PARQUET_URL = (
    "https://huggingface.co/api/datasets/Yelp/yelp_review_full/parquet/yelp_review_full/test/0.parquet"
)


def ensure_yelp_parquet(raw_dir: Path) -> Path:
    """Download the real 50,000-row HuggingFace Yelp/yelp_review_full test Parquet if missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "yelp_review_full_test.parquet"
    if not dest.exists():
        urllib.request.urlretrieve(YELP_TEST_PARQUET_URL, dest)
    return dest


def ingest_bronze(
    raw_dir: Path,
    bronze_out: Path,
    limit: int | None = None,
    inject_fault_rate: float = 0.08,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load real Yelp reviews, write immutable Bronze Parquet, and optionally inject realistic DQ faults.

    Returns (bronze_df, ground_truth_df) where ground_truth_df preserves true stars/text/fault_type
    for mathematically verifiable healing evaluation.
    """
    src = ensure_yelp_parquet(raw_dir)
    df = pd.read_parquet(src)
    if limit is not None and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)

    n = len(df)
    gt = pd.DataFrame(
        {
            "review_id": [f"yelp-{i:06d}" for i in range(n)],
            "true_stars": (df["label"].astype(int) + 1).to_numpy(),
            "true_text": df["text"].astype(str).to_numpy(),
            "injected_fault": ["none"] * n,
        }
    )

    bronze = pd.DataFrame(
        {
            "review_id": gt["review_id"].copy(),
            "stars": gt["true_stars"].astype(object).copy(),
            "text": gt["true_text"].astype(object).copy(),
        }
    )

    if inject_fault_rate > 0.0:
        rng = np.random.default_rng(seed)
        n_faults = int(n * inject_fault_rate)
        fault_indices = rng.choice(n, size=n_faults, replace=False)

        # Split faults across 6 realistic production failure modes
        # 25% malformed encoding (HTML entities + null bytes + mojibake)
        # 25% invalid rating types ("five", "4/5", "3.0 stars")
        # 25% out-of-range / missing ratings (None, 99, -1 -> requires semantic LLM/ML healing!)
        # 10% exact duplicate records appended
        # 10% missing text (unrecoverable -> must route to DLQ!)
        # 5% corrupt short text ("???", "N/A" -> must route to DLQ!)
        word_map = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        dup_rows = []

        for k, idx in enumerate(fault_indices):
            frac = k / max(n_faults, 1)
            true_star = int(gt.at[idx, "true_stars"])
            txt = str(bronze.at[idx, "text"])

            if frac < 0.25:
                bronze.at[idx, "text"] = f"&amp; {txt.replace(' ', '  ', 1)}\x00&#39;"
                gt.at[idx, "injected_fault"] = "malformed_encoding"
            elif frac < 0.50:
                variant = k % 3
                if variant == 0:
                    bronze.at[idx, "stars"] = word_map[true_star]
                elif variant == 1:
                    bronze.at[idx, "stars"] = f"{true_star}/5"
                else:
                    bronze.at[idx, "stars"] = f"{true_star}.0 stars"
                gt.at[idx, "injected_fault"] = "invalid_rating_type"
            elif frac < 0.75:
                bronze.at[idx, "stars"] = [None, 99, -1][k % 3]
                gt.at[idx, "injected_fault"] = "out_of_range_rating"
            elif frac < 0.85:
                dup_rows.append(bronze.iloc[idx].to_dict())
                gt.at[idx, "injected_fault"] = "duplicate_source"
            elif frac < 0.95:
                bronze.at[idx, "text"] = None
                gt.at[idx, "injected_fault"] = "missing_text"
            else:
                bronze.at[idx, "text"] = "N/A"
                gt.at[idx, "injected_fault"] = "corrupt_short_text"

        if dup_rows:
            bronze = pd.concat([bronze, pd.DataFrame(dup_rows)], ignore_index=True)

    # Store Bronze as stringified columns in Parquet so dirty mixed types never crash ingestion
    bronze_out.parent.mkdir(parents=True, exist_ok=True)
    bronze_storage = bronze.copy()
    bronze_storage["stars_raw"] = bronze_storage["stars"].map(lambda v: "" if pd.isna(v) else str(v))
    bronze_storage["text_raw"] = bronze_storage["text"].map(lambda v: "" if pd.isna(v) else str(v))
    bronze_storage[["review_id", "stars_raw", "text_raw"]].to_parquet(bronze_out, index=False)

    return bronze, gt
