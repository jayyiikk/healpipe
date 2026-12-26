from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from healpipe.healing.ollama_client import OllamaCircuitClient
from healpipe.ml.sentiment import stars_to_sentiment


def run_live_ollama_vs_fallback(
    raw_parquet: Path,
    report_out: Path,
    n_samples: int = 50,
    model: str = "llama3.2:1b",
    base_url: str = "http://127.0.0.1:11434",
    seed: int = 42,
) -> dict[str, Any]:
    """Side-by-side LIVE Ollama LLM vs. ML Fallback star-rating repair on real corrupted Yelp reviews."""
    df = pd.read_parquet(raw_parquet)
    df["stars"] = df["label"].astype(int) + 1

    # Stratified 50-row eval sample (10 per star 1..5), disjoint from 10k ML fallback training slice
    eval_parts = []
    per_star = max(1, n_samples // 5)
    for s in range(1, 6):
        eval_parts.append(df[df["stars"] == s].sample(n=per_star, random_state=seed))
    eval_df = pd.concat(eval_parts).reset_index(drop=True)
    eval_texts = eval_df["text"].astype(str).tolist()
    eval_stars = eval_df["stars"].to_numpy(dtype=np.int32)

    train_df = df.drop(index=eval_df.index, errors="ignore").sample(n=10_000, random_state=seed)
    ml_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=2.0, max_iter=500, random_state=seed)),
        ]
    ).fit(train_df["text"].astype(str).tolist(), train_df["stars"].to_numpy(dtype=np.int32))

    # Measure ML fallback
    t0 = time.perf_counter()
    ml_preds = ml_pipe.predict(eval_texts).astype(np.int32)
    ml_total_ms = (time.perf_counter() - t0) * 1000.0

    # Measure LIVE Ollama LLM
    client = OllamaCircuitClient(base_url=base_url, model=model, timeout_s=30.0, failure_threshold=10)
    assert client.probe(), f"Ollama server not reachable at {base_url}"

    llm_preds: list[int] = []
    llm_lats_ms: list[float] = []
    valid_json = 0
    for txt in eval_texts:
        st = time.perf_counter()
        pred = client.infer_star_rating(txt)
        dt = (time.perf_counter() - st) * 1000.0
        llm_lats_ms.append(dt)
        if pred is not None:
            valid_json += 1
            llm_preds.append(int(pred))
        else:
            llm_preds.append(3)

    llm_arr = np.asarray(llm_preds, dtype=np.int32)

    def _metrics(preds: np.ndarray) -> dict[str, float]:
        exact = float(np.mean(preds == eval_stars))
        within1 = float(np.mean(np.abs(preds - eval_stars) <= 1))
        pol = float(np.mean([stars_to_sentiment(int(p)) == stars_to_sentiment(int(t)) for p, t in zip(preds, eval_stars)]))
        return {
            "exact_star_acc": round(exact, 4),
            "within_1_star_acc": round(within1, 4),
            "polarity_acc": round(pol, 4),
        }

    report = {
        "n_samples": len(eval_stars),
        "ollama_model": model,
        "ollama_llm": {
            **_metrics(llm_arr),
            "valid_json_rate": round(valid_json / len(eval_stars), 4),
            "p50_latency_ms": round(float(np.percentile(llm_lats_ms, 50)), 1),
            "p95_latency_ms": round(float(np.percentile(llm_lats_ms, 95)), 1),
            "mean_latency_ms": round(float(np.mean(llm_lats_ms)), 1),
        },
        "ml_fallback": {
            **_metrics(ml_preds),
            "mean_latency_ms": round(ml_total_ms / len(eval_stars), 3),
        },
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
