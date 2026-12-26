from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from healpipe.domain.models import SentimentLabel

LABELS_ORDER = [SentimentLabel.NEGATIVE.value, SentimentLabel.NEUTRAL.value, SentimentLabel.POSITIVE.value]


def stars_to_sentiment(stars: int) -> str:
    if stars <= 2:
        return SentimentLabel.NEGATIVE.value
    if stars == 3:
        return SentimentLabel.NEUTRAL.value
    return SentimentLabel.POSITIVE.value


@dataclass
class SentimentResult:
    gold_df: pd.DataFrame
    metrics: dict[str, Any]
    partitions_written: dict[str, int]


def score_sentiment_and_export_gold(
    silver_df: pd.DataFrame,
    gold_dir: Path,
    seed: int = 42,
) -> SentimentResult:
    """Train & evaluate 3-class sentiment model on Silver Yelp reviews (80/20 held-out split)
    and write Hive-partitioned Gold Parquet (gold/sentiment=negative|neutral|positive/part-000.parquet).
    """
    df = silver_df.copy()
    df["true_sentiment"] = df["stars"].map(stars_to_sentiment)

    # Stratified 80/20 split for honest held-out sentiment evaluation
    idx_train, idx_val = train_test_split(
        df.index.to_numpy(),
        test_size=0.20,
        stratify=df["true_sentiment"],
        random_state=seed,
    )

    train_sub = df.loc[idx_train]
    val_sub = df.loc[idx_val]

    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True),
            ),
            ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=seed)),
        ]
    )
    pipe.fit(train_sub["text"].tolist(), train_sub["true_sentiment"].tolist())

    val_preds = pipe.predict(val_sub["text"].tolist())
    val_acc = round(float(accuracy_score(val_sub["true_sentiment"], val_preds)), 4)
    val_macro_f1 = round(float(f1_score(val_sub["true_sentiment"], val_preds, average="macro")), 4)
    cm = confusion_matrix(val_sub["true_sentiment"], val_preds, labels=LABELS_ORDER).tolist()

    # Batch-score entire Silver table for Gold enrichment
    all_probs = pipe.predict_proba(df["text"].tolist())
    class_order = list(pipe.classes_)
    pred_idx = np.argmax(all_probs, axis=1)
    df["predicted_sentiment"] = [class_order[i] for i in pred_idx]
    df["sentiment_confidence"] = np.round(np.max(all_probs, axis=1), 4)

    # Write Hive-partitioned Gold Parquet by predicted_sentiment
    gold_dir.mkdir(parents=True, exist_ok=True)
    partitions_written: dict[str, int] = {}
    for sent in LABELS_ORDER:
        part_df = df[df["predicted_sentiment"] == sent].drop(columns=["predicted_sentiment"])
        part_dir = gold_dir / f"sentiment={sent}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part_df.to_parquet(part_dir / "part-000.parquet", index=False)
        partitions_written[sent] = int(len(part_df))

    metrics: dict[str, Any] = {
        "eval_split_size": int(len(val_sub)),
        "held_out_accuracy": val_acc,
        "held_out_macro_f1": val_macro_f1,
        "labels_order": LABELS_ORDER,
        "confusion_matrix": cm,
        "sentiment_distribution": partitions_written,
    }
    return SentimentResult(gold_df=df, metrics=metrics, partitions_written=partitions_written)
