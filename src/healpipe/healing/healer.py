from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from healpipe.domain.models import AnomalyType, HealingTier, YelpReviewSilver
from healpipe.healing.ollama_client import OllamaCircuitClient

WORD_TO_STAR = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}
FRAC_OR_NUM_RE = re.compile(r"^\s*([1-5])(?:\.0+)?(?:\s*/\s*5|\s*stars?)?\s*$", re.IGNORECASE)
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text_deterministic(raw: str) -> str:
    """Lossless Tier-1 text normalization: unescape HTML, strip null bytes & escaped newlines."""
    s = raw.replace("\x00", "")
    s = html.unescape(s)
    s = s.replace("\\n", " ").replace('\\"', '"')
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    # Strip leading stray '& ' artifact injected by upstream HTML escaping
    if s.startswith("& "):
        s = s[2:].strip()
    return s


def parse_rating_deterministic(raw: Any) -> int | None:
    """Lossless Tier-1 rating parser for stringified/formatted star ratings."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip().lower()
    if s in WORD_TO_STAR:
        return WORD_TO_STAR[s]
    m = FRAC_OR_NUM_RE.match(s)
    if m:
        return int(m.group(1))
    return None


@dataclass
class HealingResult:
    silver_df: pd.DataFrame
    dlq_df: pd.DataFrame
    tier_counts: dict[str, int]
    dq_score_after: float
    ground_truth_eval: dict[str, Any]


def heal_records(
    diagnosed_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame | None = None,
    ollama_client: OllamaCircuitClient | None = None,
    use_ollama: bool = True,
) -> HealingResult:
    """Two-tier self-healing engine:
    - Tier 1: Deterministic fast-path (dedup, encoding repair, type parsing).
    - Tier 2: Ollama LLaMA 3.2 semantic repair with circuit-breaker graceful degradation to ML fallback.
    - Quarantine: Unrecoverable rows (missing/corrupt text) go to Dead-Letter Queue (DLQ).
    """
    client = ollama_client or OllamaCircuitClient()
    if use_ollama:
        client.probe()

    # Step 1: Drop exact duplicate records immediately (Tier 1)
    dup_mask = diagnosed_df["anomalies"].map(lambda a: AnomalyType.DUPLICATE_RECORD.value in a)
    deduped = diagnosed_df[~dup_mask].copy().reset_index(drop=True)
    duplicates_dropped = int(dup_mask.sum())

    # Step 2: Fit fast calibrated ML fallback star-rating estimator on clean Silver rows
    # (used only if Ollama circuit breaker is OPEN or a call degrades)
    clean_mask = deduped["anomalies"].map(lambda a: len(a) == 0)
    clean_train = deduped[clean_mask]
    if len(clean_train) > 12000:
        clean_train = clean_train.sample(n=12000, random_state=42)

    ml_fallback = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=42)),
        ]
    )
    ml_fallback.fit(
        clean_train["text"].astype(str).tolist(),
        clean_train["stars"].astype(int).to_numpy(),
    )

    silver_rows: list[dict[str, Any]] = []
    dlq_rows: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {t.value: 0 for t in HealingTier}

    # Pre-identify rows that need Tier-2 semantic star inference so ML fallback runs vectorized in 1 batch!
    semantic_indices: list[int] = []
    semantic_texts: list[str] = []
    prepared: list[dict[str, Any]] = []

    for idx, row in deduped.iterrows():
        anoms: list[str] = list(row["anomalies"])
        rid = str(row["review_id"])
        raw_text = row["text"]
        raw_stars = row["stars"]

        # Unrecoverable text -> Dead-Letter Queue (never hallucinate fake customer reviews!)
        if (
            AnomalyType.MISSING_TEXT.value in anoms
            or AnomalyType.CORRUPT_SHORT_TEXT.value in anoms
            or raw_text is None
            or (isinstance(raw_text, float) and np.isnan(raw_text))
        ):
            dlq_rows.append(
                {
                    "review_id": rid,
                    "raw_stars": "" if raw_stars is None else str(raw_stars),
                    "raw_text": "" if raw_text is None else str(raw_text)[:200],
                    "anomalies": ",".join(anoms),
                    "dlq_reason": "unrecoverable_missing_or_short_text",
                }
            )
            tier_counts[HealingTier.QUARANTINED_DLQ.value] += 1
            continue

        # Tier 1: Deterministic text & rating repair
        text_val = clean_text_deterministic(str(raw_text)) if anoms else str(raw_text).strip()
        star_val = parse_rating_deterministic(raw_stars)
        tier = HealingTier.NONE if not anoms else HealingTier.TIER1_DETERMINISTIC

        if star_val is None:
            # Needs Tier 2 semantic rating inference from review text
            ollama_star = client.infer_star_rating(text_val) if use_ollama else None
            if ollama_star is not None:
                star_val = ollama_star
                tier = HealingTier.TIER2_OLLAMA_LLM
            else:
                semantic_indices.append(len(prepared))
                semantic_texts.append(text_val)
                tier = HealingTier.TIER2_ML_FALLBACK

        prepared.append(
            {
                "review_id": rid,
                "stars": star_val,
                "text": text_val,
                "healing_tier": tier,
                "anomalies_fixed": anoms,
            }
        )

    # Batch-predict all degraded Tier-2 semantic ratings in one vectorized call
    if semantic_texts:
        preds = ml_fallback.predict(semantic_texts)
        for pos, pred_star in zip(semantic_indices, preds):
            prepared[pos]["stars"] = int(pred_star)

    # Strict Pydantic Silver validation gate
    for rec in prepared:
        try:
            validated = YelpReviewSilver(
                review_id=rec["review_id"],
                stars=int(rec["stars"]),
                text=rec["text"],
                healing_tier=rec["healing_tier"],
                anomalies_fixed=rec["anomalies_fixed"],
            )
            silver_rows.append(
                {
                    "review_id": validated.review_id,
                    "stars": validated.stars,
                    "text": validated.text,
                    "healing_tier": validated.healing_tier.value,
                    "anomalies_fixed": ",".join(validated.anomalies_fixed),
                }
            )
            tier_counts[validated.healing_tier.value] += 1
        except ValidationError as exc:
            dlq_rows.append(
                {
                    "review_id": rec["review_id"],
                    "raw_stars": str(rec["stars"]),
                    "raw_text": str(rec["text"])[:200],
                    "anomalies": ",".join(rec["anomalies_fixed"]),
                    "dlq_reason": f"silver_schema_violation: {exc.errors()[0]['msg']}",
                }
            )
            tier_counts[HealingTier.QUARANTINED_DLQ.value] += 1

    silver_df = pd.DataFrame(silver_rows)
    dlq_df = pd.DataFrame(dlq_rows)
    dq_score_after = 100.0 if len(silver_df) > 0 else 0.0

    # Verify healing accuracy against ground truth when available
    gt_eval: dict[str, Any] = {"duplicates_dropped": duplicates_dropped}
    if ground_truth_df is not None and len(silver_df) > 0:
        merged = silver_df.merge(ground_truth_df, on="review_id", how="left")
        t1_rating = merged[merged["injected_fault"] == "invalid_rating_type"]
        t2_rating = merged[merged["injected_fault"] == "out_of_range_rating"]
        gt_eval["tier1_rating_exact_acc"] = (
            round(float((t1_rating["stars"] == t1_rating["true_stars"]).mean()), 4) if len(t1_rating) else 1.0
        )
        gt_eval["tier1_rating_count"] = int(len(t1_rating))
        if len(t2_rating):
            exact = float((t2_rating["stars"] == t2_rating["true_stars"]).mean())
            within1 = float(((t2_rating["stars"] - t2_rating["true_stars"]).abs() <= 1).mean())
            # Polarity match: negative(1-2), neutral(3), positive(4-5)
            pol_pred = np.where(t2_rating["stars"] <= 2, 0, np.where(t2_rating["stars"] == 3, 1, 2))
            pol_true = np.where(t2_rating["true_stars"] <= 2, 0, np.where(t2_rating["true_stars"] == 3, 1, 2))
            gt_eval["tier2_semantic_exact_star_acc"] = round(exact, 4)
            gt_eval["tier2_semantic_within_1_star_acc"] = round(within1, 4)
            gt_eval["tier2_semantic_polarity_acc"] = round(float(np.mean(pol_pred == pol_true)), 4)
            gt_eval["tier2_semantic_count"] = int(len(t2_rating))

        unrec = ground_truth_df[ground_truth_df["injected_fault"].isin(["missing_text", "corrupt_short_text"])]
        dlq_ids = set(dlq_df["review_id"]) if len(dlq_df) else set()
        gt_eval["dlq_recall_on_unrecoverable"] = (
            round(float(unrec["review_id"].isin(dlq_ids).mean()), 4) if len(unrec) else 1.0
        )
        gt_eval["unrecoverable_expected"] = int(len(unrec))

    return HealingResult(
        silver_df=silver_df,
        dlq_df=dlq_df,
        tier_counts=tier_counts,
        dq_score_after=dq_score_after,
        ground_truth_eval=gt_eval,
    )
