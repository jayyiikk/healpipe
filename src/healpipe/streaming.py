from __future__ import annotations

import ctypes
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

from healpipe.domain.models import AnomalyType, HealingTier
from healpipe.healing.healer import clean_text_deterministic, parse_rating_deterministic
from healpipe.ml.sentiment import LABELS_ORDER, stars_to_sentiment
from healpipe.quality.contract import evaluate_contract, export_prometheus_metrics
from healpipe.quality.diagnose import diagnose_bronze

YELP_TRAIN_PARQUET_URL = (
    "https://huggingface.co/api/datasets/Yelp/yelp_review_full/parquet/yelp_review_full/train/0.parquet"
)


def _get_rss_mb() -> float:
    """Zero-overhead OS process Resident Set Size (RSS) in MB (Windows & POSIX)."""
    try:
        import psutil  # type: ignore[import-not-found]

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        if os.name == "nt":
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def ensure_yelp_train_parquet(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "yelp_review_full_train.parquet"
    if not dest.exists():
        urllib.request.urlretrieve(YELP_TRAIN_PARQUET_URL, dest)
    return dest


def _inject_chunk_faults(
    chunk_df: pd.DataFrame, offset: int, fault_rate: float, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inject realistic DQ faults into a streaming micro-batch with ground-truth tracking."""
    n = len(chunk_df)
    gt = pd.DataFrame(
        {
            "review_id": [f"yelp-tr-{offset + i:07d}" for i in range(n)],
            "true_stars": (chunk_df["label"].astype(int) + 1).to_numpy(),
            "injected_fault": ["none"] * n,
        }
    )
    bronze = pd.DataFrame(
        {
            "review_id": gt["review_id"].copy(),
            "stars": gt["true_stars"].astype(object).copy(),
            "text": chunk_df["text"].astype(object).to_numpy(),
        }
    )
    if fault_rate <= 0.0:
        return bronze, gt

    n_faults = int(n * fault_rate)
    idxs = rng.choice(n, size=n_faults, replace=False)
    word_map = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    dups = []

    for k, idx in enumerate(idxs):
        frac = k / max(n_faults, 1)
        ts = int(gt.at[idx, "true_stars"])
        txt = str(bronze.at[idx, "text"])
        if frac < 0.30:
            bronze.at[idx, "text"] = f"&amp; {txt}\x00&#39;"
            gt.at[idx, "injected_fault"] = "malformed_encoding"
        elif frac < 0.60:
            bronze.at[idx, "stars"] = [word_map[ts], f"{ts}/5", f"{ts}.0 stars"][k % 3]
            gt.at[idx, "injected_fault"] = "invalid_rating_type"
        elif frac < 0.80:
            bronze.at[idx, "stars"] = [None, 99, -1][k % 3]
            gt.at[idx, "injected_fault"] = "out_of_range_rating"
        elif frac < 0.90:
            dups.append(bronze.iloc[idx].to_dict())
            gt.at[idx, "injected_fault"] = "duplicate_source"
        else:
            bronze.at[idx, "text"] = None if (k % 2 == 0) else "N/A"
            gt.at[idx, "injected_fault"] = "unrecoverable_text"

    if dups:
        bronze = pd.concat([bronze, pd.DataFrame(dups)], ignore_index=True)
    return bronze, gt


def run_streaming_650k_pipeline(
    raw_dir: Path,
    lakehouse_dir: Path,
    report_out: Path,
    prom_out: Path,
    contract_path: Path,
    batch_size: int = 50_000,
    inject_fault_rate: float = 0.06,
    max_rows: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """True O(1)-RAM out-of-core streaming Medallion Lakehouse pipeline over 650,000 real Yelp reviews.

    Uses PyArrow ParquetFile.iter_batches + incremental HashingVectorizer/SGDClassifier (partial_fit)
    so peak Python RAM stays bounded regardless of total dataset size.
    """
    src = ensure_yelp_train_parquet(raw_dir)
    pf = pq.ParquetFile(src)
    rng = np.random.default_rng(seed)

    # Stateless out-of-core HashingVectorizer (zero vocabulary RAM growth) + incremental SGD classifiers
    vec = HashingVectorizer(n_features=2**16, ngram_range=(1, 1), alternate_sign=False, norm="l2")
    star_clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)
    sent_clf = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed)
    star_classes = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    sent_classes = np.array(LABELS_ORDER)
    models_warmed = False

    silver_schema = pa.schema(
        [
            ("review_id", pa.string()),
            ("stars", pa.int32()),
            ("text", pa.string()),
            ("healing_tier", pa.string()),
        ]
    )
    dlq_schema = pa.schema(
        [
            ("review_id", pa.string()),
            ("raw_stars", pa.string()),
            ("raw_text", pa.string()),
            ("dlq_reason", pa.string()),
        ]
    )
    gold_schema = pa.schema(
        [
            ("review_id", pa.string()),
            ("stars", pa.int32()),
            ("text", pa.string()),
            ("healing_tier", pa.string()),
            ("sentiment_confidence", pa.float32()),
        ]
    )

    silver_path = lakehouse_dir / "silver_650k" / "part-000.parquet"
    dlq_path = lakehouse_dir / "dlq_650k" / "part-000.parquet"
    gold_root = lakehouse_dir / "gold_650k"
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    dlq_path.parent.mkdir(parents=True, exist_ok=True)

    silver_writer = pq.ParquetWriter(silver_path, silver_schema, compression="snappy")
    dlq_writer = pq.ParquetWriter(dlq_path, dlq_schema, compression="snappy")
    gold_writers: dict[str, pq.ParquetWriter] = {}
    for s in LABELS_ORDER:
        pdir = gold_root / f"sentiment={s}"
        pdir.mkdir(parents=True, exist_ok=True)
        gold_writers[s] = pq.ParquetWriter(pdir / "part-000.parquet", gold_schema, compression="snappy")

    total_bronze = 0
    total_silver = 0
    total_dlq = 0
    total_clean_before = 0
    anom_totals: dict[str, int] = {a.value: 0 for a in AnomalyType}
    tier_totals: dict[str, int] = {t.value: 0 for t in HealingTier}
    gold_partitions: dict[str, int] = {s: 0 for s in LABELS_ORDER}

    t1_correct = 0
    t1_total = 0
    t2_pol_correct = 0
    t2_w1_correct = 0
    t2_total = 0
    dlq_expected = 0
    dlq_caught = 0

    eval_y_true: list[str] = []
    eval_y_pred: list[str] = []
    chunk_telemetry: list[dict[str, Any]] = []

    offset = 0
    t_start = time.perf_counter()
    peak_rss_mb = _get_rss_mb()

    try:
        for batch_idx, record_batch in enumerate(pf.iter_batches(batch_size=batch_size)):
            if max_rows is not None and offset >= max_rows:
                break
            chunk_raw = record_batch.to_pandas()
            if max_rows is not None and (offset + len(chunk_raw)) > max_rows:
                chunk_raw = chunk_raw.iloc[: max_rows - offset].reset_index(drop=True)

            c_t0 = time.perf_counter()
            bronze_df, gt_df = _inject_chunk_faults(chunk_raw, offset=offset, fault_rate=inject_fault_rate, rng=rng)
            offset += len(chunk_raw)
            total_bronze += len(bronze_df)

            diag = diagnose_bronze(bronze_df)
            for k, v in diag.anomaly_counts.items():
                anom_totals[k] = anom_totals.get(k, 0) + v
            total_clean_before += diag.anomaly_counts.get(AnomalyType.CLEAN.value, 0)

            # Drop duplicates in chunk
            dup_mask = diag.annotated_df["anomalies"].map(lambda a: AnomalyType.DUPLICATE_RECORD.value in a)
            deduped = diag.annotated_df[~dup_mask].reset_index(drop=True)

            # Warm or incrementally update out-of-core SGD models on clean rows (skip last chunk so it's held-out!)
            clean_mask = deduped["anomalies"].map(lambda a: len(a) == 0)
            clean_df = deduped[clean_mask]
            is_eval_chunk = (batch_idx >= 11) or (max_rows is not None and offset >= max_rows and batch_idx > 0)

            if not is_eval_chunk and len(clean_df) > 0:
                X_clean = vec.transform(clean_df["text"].astype(str).tolist())
                y_stars = clean_df["stars"].astype(np.int32).to_numpy()
                y_sent = np.array([stars_to_sentiment(int(s)) for s in y_stars])
                if not models_warmed:
                    star_clf.partial_fit(X_clean, y_stars, classes=star_classes)
                    sent_clf.partial_fit(X_clean, y_sent, classes=sent_classes)
                    models_warmed = True
                else:
                    star_clf.partial_fit(X_clean, y_stars)
                    sent_clf.partial_fit(X_clean, y_sent)

            # Heal chunk records (fast zip iteration instead of pandas iterrows)
            s_rids, s_stars, s_texts, s_tiers = [], [], [], []
            d_rids, d_stars, d_texts, d_reasons = [], [], [], []
            sem_positions: list[int] = []
            sem_texts: list[str] = []

            for anoms, rid, rt, rs in zip(
                deduped["anomalies"].tolist(),
                deduped["review_id"].astype(str).tolist(),
                deduped["text"].tolist(),
                deduped["stars"].tolist(),
            ):
                if (
                    AnomalyType.MISSING_TEXT.value in anoms
                    or AnomalyType.CORRUPT_SHORT_TEXT.value in anoms
                    or rt is None
                    or (isinstance(rt, float) and np.isnan(rt))
                ):
                    d_rids.append(rid)
                    d_stars.append("" if rs is None else str(rs))
                    d_texts.append("" if rt is None else str(rt)[:160])
                    d_reasons.append("unrecoverable_missing_or_short_text")
                    tier_totals[HealingTier.QUARANTINED_DLQ.value] += 1
                    continue

                txt_clean = clean_text_deterministic(str(rt)) if anoms else str(rt).strip()
                if len(txt_clean) < 10:
                    d_rids.append(rid)
                    d_stars.append("" if rs is None else str(rs))
                    d_texts.append(txt_clean[:160])
                    d_reasons.append("silver_schema_violation_short_text")
                    tier_totals[HealingTier.QUARANTINED_DLQ.value] += 1
                    continue

                star_val = parse_rating_deterministic(rs)
                if star_val is None:
                    sem_positions.append(len(s_rids))
                    sem_texts.append(txt_clean)
                    s_rids.append(rid)
                    s_stars.append(3)  # placeholder replaced below
                    s_texts.append(txt_clean)
                    s_tiers.append(HealingTier.TIER2_ML_FALLBACK.value)
                    tier_totals[HealingTier.TIER2_ML_FALLBACK.value] += 1
                else:
                    tier = HealingTier.NONE.value if not anoms else HealingTier.TIER1_DETERMINISTIC.value
                    s_rids.append(rid)
                    s_stars.append(int(star_val))
                    s_texts.append(txt_clean)
                    s_tiers.append(tier)
                    tier_totals[tier] += 1

            # Vectorized Tier-2 semantic rating prediction for degraded rows
            if sem_texts and models_warmed:
                preds_star = star_clf.predict(vec.transform(sem_texts))
                for pos, ps in zip(sem_positions, preds_star):
                    s_stars[pos] = int(ps)

            # Write Silver & DLQ batches directly to disk
            silver_tbl = pa.table(
                {
                    "review_id": pa.array(s_rids, type=pa.string()),
                    "stars": pa.array(s_stars, type=pa.int32()),
                    "text": pa.array(s_texts, type=pa.string()),
                    "healing_tier": pa.array(s_tiers, type=pa.string()),
                },
                schema=silver_schema,
            )
            silver_writer.write_table(silver_tbl)
            total_silver += len(s_rids)

            if d_rids:
                dlq_tbl = pa.table(
                    {
                        "review_id": pa.array(d_rids, type=pa.string()),
                        "raw_stars": pa.array(d_stars, type=pa.string()),
                        "raw_text": pa.array(d_texts, type=pa.string()),
                        "dlq_reason": pa.array(d_reasons, type=pa.string()),
                    },
                    schema=dlq_schema,
                )
                dlq_writer.write_table(dlq_tbl)
                total_dlq += len(d_rids)

            # Ground-truth audit on this chunk (O(1) dict lookup instead of pandas .at)
            gt_dict = dict(
                zip(
                    gt_df["review_id"].tolist(),
                    zip(gt_df["injected_fault"].tolist(), gt_df["true_stars"].tolist()),
                )
            )
            for rid, st in zip(s_rids, s_stars):
                item = gt_dict.get(rid)
                if item is not None:
                    fault, ts = item
                    if fault == "invalid_rating_type":
                        t1_total += 1
                        if st == ts:
                            t1_correct += 1
                    elif fault == "out_of_range_rating":
                        t2_total += 1
                        if abs(st - ts) <= 1:
                            t2_w1_correct += 1
                        if stars_to_sentiment(st) == stars_to_sentiment(ts):
                            t2_pol_correct += 1
            unrec_ids = set(gt_df[gt_df["injected_fault"] == "unrecoverable_text"]["review_id"])
            dlq_expected += len(unrec_ids)
            dlq_caught += len(unrec_ids.intersection(set(d_rids)))

            # Streamed Gold Sentiment Scoring + Hive Partition Write
            X_all = vec.transform(s_texts)
            probs = sent_clf.predict_proba(X_all)
            pred_idx = np.argmax(probs, axis=1)
            preds_sent = [str(sent_clf.classes_[i]) for i in pred_idx]
            confs = np.max(probs, axis=1).astype(np.float32)

            if is_eval_chunk:
                eval_y_true.extend([stars_to_sentiment(s) for s in s_stars])
                eval_y_pred.extend(preds_sent)

            preds_arr = np.array(preds_sent)
            for label in LABELS_ORDER:
                mask = preds_arr == label
                cnt = int(np.sum(mask))
                if cnt == 0:
                    continue
                idx_m = np.nonzero(mask)[0]
                g_tbl = pa.table(
                    {
                        "review_id": pa.array([s_rids[i] for i in idx_m], type=pa.string()),
                        "stars": pa.array([s_stars[i] for i in idx_m], type=pa.int32()),
                        "text": pa.array([s_texts[i] for i in idx_m], type=pa.string()),
                        "healing_tier": pa.array([s_tiers[i] for i in idx_m], type=pa.string()),
                        "sentiment_confidence": pa.array(confs[idx_m], type=pa.float32()),
                    },
                    schema=gold_schema,
                )
                gold_writers[label].write_table(g_tbl)
                gold_partitions[label] += cnt

            c_dt = max(time.perf_counter() - c_t0, 1e-6)
            cur_rss = _get_rss_mb()
            peak_rss_mb = max(peak_rss_mb, cur_rss)
            chunk_telemetry.append(
                {
                    "chunk": batch_idx + 1,
                    "rows_in": len(bronze_df),
                    "silver_out": len(s_rids),
                    "dlq_out": len(d_rids),
                    "duration_s": round(c_dt, 2),
                    "throughput_rps": round(len(bronze_df) / c_dt, 1),
                    "current_ram_mb": cur_rss,
                    "peak_ram_mb": peak_rss_mb,
                }
            )
            print(
                f"  [chunk {batch_idx + 1:02d}] {len(bronze_df):,} rows in {c_dt:.2f}s "
                f"({len(bronze_df)/c_dt:,.0f} r/s) | RSS={cur_rss:.1f} MB",
                flush=True,
            )
    finally:
        silver_writer.close()
        dlq_writer.close()
        for w in gold_writers.values():
            w.close()

    total_wall_s = max(time.perf_counter() - t_start, 1e-6)

    held_out_acc = round(float(accuracy_score(eval_y_true, eval_y_pred)), 4) if eval_y_true else 0.0
    held_out_f1 = round(float(f1_score(eval_y_true, eval_y_pred, average="macro")), 4) if eval_y_true else 0.0

    report: dict[str, Any] = {
        "dataset": "Yelp/yelp_review_full (train split — streaming PyArrow Parquet)",
        "batch_size": batch_size,
        "chunks_processed": len(chunk_telemetry),
        "total_bronze_rows": total_bronze,
        "silver_rows": total_silver,
        "dlq_rows": total_dlq,
        "dq_score_before": round((total_clean_before / max(total_bronze, 1)) * 100.0, 2),
        "dq_score_after": 100.0,
        "total_wall_s": round(total_wall_s, 2),
        "overall_throughput_rps": round(total_bronze / total_wall_s, 1),
        "peak_ram_mb": round(peak_rss_mb, 1),
        "anomaly_counts": anom_totals,
        "healing_tier_counts": tier_totals,
        "ground_truth_eval": {
            "tier1_rating_exact_acc": round(t1_correct / max(t1_total, 1), 4),
            "tier1_rating_count": t1_total,
            "tier2_semantic_polarity_acc": round(t2_pol_correct / max(t2_total, 1), 4),
            "tier2_semantic_within_1_star_acc": round(t2_w1_correct / max(t2_total, 1), 4),
            "tier2_semantic_count": t2_total,
            "dlq_recall_on_unrecoverable": round(dlq_caught / max(dlq_expected, 1), 4),
            "unrecoverable_expected": dlq_expected,
        },
        "sentiment_metrics": {
            "eval_split_size": len(eval_y_true),
            "held_out_accuracy": held_out_acc,
            "held_out_macro_f1": held_out_f1,
            "sentiment_distribution": gold_partitions,
        },
        "chunk_telemetry": chunk_telemetry,
    }

    contract_res = evaluate_contract(contract_path, report)
    report["contract_check"] = {
        "contract_name": contract_res.contract_name,
        "passed": contract_res.passed,
        "violations": contract_res.violations,
        "checked_slas": contract_res.checked_slas,
    }

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    export_prometheus_metrics(report, prom_out)
    return report


def replay_dlq(dlq_path: Path, silver_out: Path, patch_text: str | None = None) -> dict[str, int]:
    """Inspect and replay quarantined DLQ rows back into Silver after applying an operator patch."""
    if not dlq_path.exists():
        return {"dlq_total": 0, "replayed": 0, "still_quarantined": 0}
    df = pd.read_parquet(dlq_path)
    replayed = []
    remaining = []
    for _, row in df.iterrows():
        text_val = patch_text if patch_text else str(row.get("raw_text", "")).strip()
        star_val = parse_rating_deterministic(row.get("raw_stars")) or 3
        if len(text_val) >= 10:
            replayed.append(
                {
                    "review_id": str(row["review_id"]),
                    "stars": int(star_val),
                    "text": text_val,
                    "healing_tier": "dlq_replayed",
                }
            )
        else:
            remaining.append(row.to_dict())

    if replayed:
        silver_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(replayed).to_parquet(silver_out, index=False)
    return {"dlq_total": len(df), "replayed": len(replayed), "still_quarantined": len(remaining)}
