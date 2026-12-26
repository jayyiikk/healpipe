from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class AnomalyType(str, Enum):
    CLEAN = "clean"
    MISSING_TEXT = "missing_text"
    CORRUPT_SHORT_TEXT = "corrupt_short_text"
    MALFORMED_ENCODING = "malformed_encoding"
    INVALID_RATING_TYPE = "invalid_rating_type"
    OUT_OF_RANGE_RATING = "out_of_range_rating"
    DUPLICATE_RECORD = "duplicate_record"


class HealingTier(str, Enum):
    NONE = "none"
    TIER1_DETERMINISTIC = "tier1_deterministic"
    TIER2_OLLAMA_LLM = "tier2_ollama_llm"
    TIER2_ML_FALLBACK = "tier2_ml_fallback"
    QUARANTINED_DLQ = "quarantined_dlq"


class SentimentLabel(str, Enum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class YelpReviewSilver(BaseModel):
    """Strict Silver-layer data contract. No healed row enters Silver without passing this schema."""

    review_id: str = Field(min_length=3)
    stars: int = Field(ge=1, le=5)
    text: str = Field(min_length=10)
    healing_tier: HealingTier = HealingTier.NONE
    anomalies_fixed: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def text_must_be_clean(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 10:
            raise ValueError("review text must be at least 10 non-whitespace characters")
        if "\x00" in cleaned:
            raise ValueError("review text contains null control bytes")
        return cleaned


class StageProfile(BaseModel):
    stage: str
    rows_in: int
    rows_out: int
    duration_s: float
    throughput_rows_per_s: float
    peak_ram_mb: float


class PipelineHealthReport(BaseModel):
    dataset: str
    total_bronze_rows: int
    silver_rows: int
    dlq_rows: int
    dq_score_before: float
    dq_score_after: float
    anomaly_counts: dict[str, int]
    healing_tier_counts: dict[str, int]
    ground_truth_eval: dict[str, Any]
    sentiment_metrics: dict[str, Any]
    ollama_status: dict[str, Any]
    stage_profiles: list[StageProfile]
