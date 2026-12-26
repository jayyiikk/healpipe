from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from healpipe.domain.models import PipelineHealthReport

BG = "#FAF8F4"
PANEL = "#FFFFFF"
INK = "#1D242B"
MUTED = "#5C6670"
GRID = "#E6E0D6"
FOREST = "#1B6B4F"
TERRACOTTA = "#C86442"
SLATE = "#3B5998"
AMBER = "#C68B2C"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_dq_and_healing(report: PipelineHealthReport, out_path: Path) -> Path:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=220)
    fig.patch.set_facecolor(BG)

    # Panel 1: Detected DQ Anomalies (excluding 'clean')
    anoms = {k: v for k, v in report.anomaly_counts.items() if k != "clean" and v > 0}
    items = sorted(anoms.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ") for k, _ in items]
    vals = [v for _, v in items]
    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=TERRACOTTA, height=0.60, edgecolor=INK, linewidth=0.4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.set_xlabel("Flagged Bronze Records")
    ax1.set_title("Detected Data Quality Anomalies (Real Yelp + Injected Faults)", fontsize=10.8, pad=10)
    ax1.set_xlim(0, max(vals) * 1.25 if vals else 10)
    ax1.grid(True, axis="x")
    for b, v in zip(bars, vals):
        ax1.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.8)

    # Panel 2: Self-Healing Outcome Funnel
    tiers = report.healing_tier_counts
    t_labels = ["Clean\n(Pass-Through)", "Tier-1\nDeterministic", "Tier-2 Semantic\n(LLM/ML)", "Quarantined\n(DLQ)"]
    t_vals = [
        tiers.get("none", 0),
        tiers.get("tier1_deterministic", 0),
        tiers.get("tier2_ollama_llm", 0) + tiers.get("tier2_ml_fallback", 0),
        tiers.get("quarantined_dlq", 0),
    ]
    t_colors = [FOREST, SLATE, AMBER, TERRACOTTA]
    b2 = ax2.bar(t_labels, t_vals, color=t_colors, width=0.56, edgecolor=INK, linewidth=0.4)
    ax2.set_ylabel("Record Count")
    ax2.set_title("Self-Healing Resolution Breakdown", fontsize=10.8, pad=10)
    ax2.set_ylim(0, max(t_vals) * 1.20)
    ax2.grid(True, axis="y")
    for b, v in zip(b2, t_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(t_vals) * 0.02, f"{v:,}", ha="center", fontsize=8.8, fontweight="bold")

    gt = report.ground_truth_eval
    summary = (
        f"DQ Score: {report.dq_score_before:.1f}% → {report.dq_score_after:.1f}%\n"
        f"Tier-1 Exact Rating Acc: {gt.get('tier1_rating_exact_acc', 1.0):.1%}\n"
        f"Tier-2 Polarity Acc: {gt.get('tier2_semantic_polarity_acc', 0.0):.1%} "
        f"(±1★: {gt.get('tier2_semantic_within_1_star_acc', 0.0):.1%})\n"
        f"DLQ Recall (Unrecoverable): {gt.get('dlq_recall_on_unrecoverable', 1.0):.1%}"
    )
    ax2.text(
        0.48,
        0.65,
        summary,
        transform=ax2.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG, "edgecolor": GRID},
    )

    fig.suptitle(
        f"HealPipe — Automated DQ Diagnosis & Two-Tier Self-Healing (n = {report.total_bronze_rows:,} Bronze Rows)",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_sentiment_and_confusion(report: PipelineHealthReport, out_path: Path) -> Path:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=220)
    fig.patch.set_facecolor(BG)

    sm = report.sentiment_metrics
    dist = sm["sentiment_distribution"]
    cats = ["negative", "neutral", "positive"]
    counts = [dist.get(c, 0) for c in cats]
    colors = [TERRACOTTA, AMBER, FOREST]

    b1 = ax1.bar([c.title() for c in cats], counts, color=colors, width=0.52, edgecolor=INK, linewidth=0.4)
    ax1.set_ylabel("Gold Hive Partition Rows")
    ax1.set_title("Gold Layer Sentiment Distribution (Hive-Partitioned Parquet)", fontsize=10.8, pad=10)
    ax1.set_ylim(0, max(counts) * 1.22)
    ax1.grid(True, axis="y")
    for b, v in zip(b1, counts):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(counts) * 0.02, f"{v:,}", ha="center", fontsize=9.2, fontweight="bold")

    # Panel 2: Normalized Confusion Matrix on 20% Held-Out Real Yelp Reviews
    cm = np.asarray(sm["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    im = ax2.imshow(cm_norm, cmap="YlGn", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(["Negative\n(1-2★)", "Neutral\n(3★)", "Positive\n(4-5★)"], fontsize=9)
    ax2.set_yticklabels(["Negative (1-2★)", "Neutral (3★)", "Positive (4-5★)"], fontsize=9)
    ax2.set_xlabel("Predicted Sentiment")
    ax2.set_ylabel("True Yelp Star Polarity")
    ax2.set_title(
        f"Held-Out Confusion Matrix (n = {sm['eval_split_size']:,} | Acc={sm['held_out_accuracy']:.1%}, F1={sm['held_out_macro_f1']:.3f})",
        fontsize=10.3,
        pad=10,
    )
    for i in range(3):
        for j in range(3):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_color = "#FFFFFF" if val > 0.55 else INK
            ax2.text(j, i, f"{val:.1%}\n({cnt:,})", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle(
        "HealPipe Gold Enrichment — Batch Sentiment Analysis on Real Yelp Reviews",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_throughput_and_memory(report: PipelineHealthReport, out_path: Path) -> Path:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=220)
    fig.patch.set_facecolor(BG)

    stages = [p.stage.replace("_", "\n") for p in report.stage_profiles]
    durs = [p.duration_s for p in report.stage_profiles]
    rams = [p.peak_ram_mb for p in report.stage_profiles]
    tputs = [p.throughput_rows_per_s for p in report.stage_profiles]

    b1 = ax1.bar(stages, durs, color=[SLATE, AMBER, TERRACOTTA, FOREST], width=0.54, edgecolor=INK, linewidth=0.4)
    ax1.set_ylabel("Wall-Clock Duration (seconds)")
    ax1.set_title("Stage Execution Time & Throughput", fontsize=11, pad=10)
    ax1.set_ylim(0, max(durs) * 1.28)
    ax1.grid(True, axis="y")
    for b, d, tp in zip(b1, durs, tputs):
        ax1.text(b.get_x() + b.get_width() / 2, d + max(durs) * 0.03, f"{d:.2f}s\n({tp:,.0f} r/s)", ha="center", fontsize=8.2, fontweight="bold")

    b2 = ax2.bar(stages, rams, color=[SLATE, AMBER, TERRACOTTA, FOREST], width=0.54, edgecolor=INK, linewidth=0.4)
    ax2.set_ylabel("Peak Traced Memory (MB)")
    ax2.set_title("Stage Peak RAM Footprint (tracemalloc)", fontsize=11, pad=10)
    ax2.set_ylim(0, max(rams) * 1.25)
    ax2.grid(True, axis="y")
    for b, r in zip(b2, rams):
        ax2.text(b.get_x() + b.get_width() / 2, r + max(rams) * 0.03, f"{r:.1f} MB", ha="center", fontsize=8.6, fontweight="bold")

    total_s = sum(durs)
    fig.suptitle(
        f"HealPipe Observability — End-to-End Medallion Profile ({report.total_bronze_rows:,} rows in {total_s:.1f}s)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_streaming_650k(report_dict: dict, out_path: Path) -> Path:
    _apply_style()
    chunks = report_dict["chunk_telemetry"]
    xs = [c["chunk"] for c in chunks]
    tputs = [c["throughput_rps"] for c in chunks]
    cur_rams = [c["current_ram_mb"] for c in chunks]
    peak_rams = [c["peak_ram_mb"] for c in chunks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=220)
    fig.patch.set_facecolor(BG)

    ax1.plot(xs, tputs, marker="o", color=FOREST, lw=2.3, ms=6.0, label="Chunk Throughput (rows/s)")
    ax1.axhline(
        report_dict["overall_throughput_rps"],
        color=TERRACOTTA,
        ls="--",
        lw=1.5,
        label=f"Overall Mean ({report_dict['overall_throughput_rps']:,.0f} rows/s)",
    )
    ax1.set_title("Sustained Streaming Throughput (50k-Row Micro-Batches)", fontsize=10.8, pad=10)
    ax1.set_xlabel("Streaming Micro-Batch Index (50,000 rows each)")
    ax1.set_ylabel("Throughput (rows / second)")
    ax1.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.8)
    ax1.grid(True)

    ax2.plot(xs, cur_rams, marker="o", color=SLATE, lw=2.2, ms=5.5, label="Live Traced Heap (MB)")
    ax2.plot(xs, peak_rams, marker="s", color=TERRACOTTA, lw=2.0, ls="--", ms=5.0, label="Cumulative Peak RAM (MB)")
    ax2.set_title("Bounded O(1) Memory Footprint Across 650k+ Rows", fontsize=10.8, pad=10)
    ax2.set_xlabel("Streaming Micro-Batch Index (50,000 rows each)")
    ax2.set_ylabel("Traced Python Memory (MB)")
    ax2.set_ylim(0, max(peak_rams) * 1.25)
    ax2.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.8)
    ax2.grid(True)

    fig.suptitle(
        f"HealPipe V2 Out-of-Core Streaming — {report_dict['total_bronze_rows']:,} Real Yelp Rows "
        f"in {report_dict['total_wall_s']:.1f}s (Peak {report_dict['peak_ram_mb']:.0f} MB)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_all_charts(report: PipelineHealthReport, fig_dir: Path) -> list[Path]:
    return [
        plot_dq_and_healing(report, fig_dir / "01_dq_diagnosis_and_healing.png"),
        plot_sentiment_and_confusion(report, fig_dir / "02_sentiment_and_confusion.png"),
        plot_throughput_and_memory(report, fig_dir / "03_pipeline_throughput_and_memory.png"),
    ]
