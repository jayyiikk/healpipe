from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from healpipe.domain.models import AnomalyType

ENCODING_RE = re.compile(r"(?:&amp;|&#39;|&quot;|&lt;|&gt;|\x00|\\n|\\\"|Ã©|â€™)")
VALID_INT_STR_RE = re.compile(r"^[1-5]$")


@dataclass
class DiagnosisResult:
    annotated_df: pd.DataFrame
    anomaly_counts: dict[str, int]
    dq_score: float


def diagnose_bronze(bronze_df: pd.DataFrame) -> DiagnosisResult:
    """Vectorized data-quality diagnosis classifying every Bronze record into DQ anomaly classes."""
    df = bronze_df.copy()
    n = len(df)

    # 1. Exact duplicates by review_id
    is_dup = df.duplicated(subset=["review_id"], keep="first")

    # 2. Text checks
    text_series = df["text"]
    is_missing_text = text_series.isna() | (text_series.astype(str).str.strip() == "")
    text_str = text_series.fillna("").astype(str)
    is_short_text = (~is_missing_text) & (text_str.str.strip().str.len() < 10)
    is_malformed_enc = (~is_missing_text) & (~is_short_text) & text_str.str.contains(ENCODING_RE, regex=True)

    # 3. Rating checks
    stars_series = df["stars"]
    is_missing_star = stars_series.isna() | (stars_series.astype(str).str.strip() == "")
    stars_str = stars_series.fillna("").astype(str).str.strip()
    is_valid_star = stars_str.str.match(VALID_INT_STR_RE)

    # Distinguish numeric out-of-range (e.g., 99, -1, None) from stringified type errors ("five", "4/5")
    num_stars = pd.to_numeric(stars_str, errors="coerce")
    is_out_of_range = is_missing_star | (num_stars.notna() & (~is_valid_star))
    is_invalid_type = (~is_missing_star) & num_stars.isna()

    anomalies_list: list[list[str]] = []
    counts: dict[str, int] = {a.value: 0 for a in AnomalyType}

    for dup, mt, st, me, oor, it in zip(
        is_dup, is_missing_text, is_short_text, is_malformed_enc, is_out_of_range, is_invalid_type
    ):
        row_anoms: list[str] = []
        if dup:
            row_anoms.append(AnomalyType.DUPLICATE_RECORD.value)
        if mt:
            row_anoms.append(AnomalyType.MISSING_TEXT.value)
        if st:
            row_anoms.append(AnomalyType.CORRUPT_SHORT_TEXT.value)
        if me:
            row_anoms.append(AnomalyType.MALFORMED_ENCODING.value)
        if oor:
            row_anoms.append(AnomalyType.OUT_OF_RANGE_RATING.value)
        if it:
            row_anoms.append(AnomalyType.INVALID_RATING_TYPE.value)

        if not row_anoms:
            counts[AnomalyType.CLEAN.value] += 1
        else:
            for a in row_anoms:
                counts[a] += 1
        anomalies_list.append(row_anoms)

    df["anomalies"] = anomalies_list
    clean_count = counts[AnomalyType.CLEAN.value]
    dq_score = round((clean_count / max(n, 1)) * 100.0, 2)
    return DiagnosisResult(annotated_df=df, anomaly_counts=counts, dq_score=dq_score)
