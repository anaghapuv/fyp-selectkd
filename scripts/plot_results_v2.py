"""
plot_results_v2.py -- Generate publication-quality training curves & benchmark charts.

Reads `metrics_history.jsonl` from checkpoint directories and `metrics.json`
from `results_v2/`, saving PNG charts for the FYP report and viva.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_history(ckpt_dir: Path) -> list[dict]:
    hist_path = ckpt_dir / "metrics_history.jsonl"
    if not hist_path.exists():
        return []
    return [json.loads(l) for l in hist_path.open(encoding="utf-8") if l.strip()]


def plot_training_curves(runs: list[tuple[str, Path]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    plotted = False

    for label, ckpt_dir in runs:
        rows = load_history(ckpt_dir)
        if not rows:
            continue
        plotted = True
        steps = [r["step"] for r in rows]
        axes[0].plot(steps, [r["total_loss"] for r in rows], label=label, linewidth=2)
        axes[1].plot(steps, [r["ce_loss"] for r in rows], label=label, linewidth=2)
        axes[2].plot(steps, [r["kd_loss"] for r in rows], label=label, linewidth=2)

    if not plotted:
        plt.close(fig)
        print("[Plot] No metrics_history.jsonl files found; skipping training curves.")
        return

    titles = ["Total Hybrid Loss", "Ground-Truth SFT (CE) Loss", "Top-K Tail-Exact KD Loss"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "training_curves_v2.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_benchmark_comparison(results_dir: Path, out_dir: Path) -> None:
    bars: list[tuple[str, float, str]] = [
        ("Untrained 0.5B\n(Report Baseline)", 41.77, "#64748b"),
        ("Vanilla KD\n(Original Buggy)", 33.74, "#ef4444"),
        ("Fixed SelecTKD\n(Original Buggy)", 36.85, "#f97316"),
        ("Learned Hard\n(Original Buggy)", 28.43, "#dc2626"),
    ]

    for metrics_path in sorted(results_dir.glob("*/gsm8k/metrics.json")):
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        tag = metrics_path.parent.parent.name
        if "teacher" in tag:
            color = "#0ea5e9"
        elif "context" in tag or "learned_v2" in tag:
            color = "#10b981"
        elif "uniform" in tag or "fixed_v2" in tag:
            color = "#3b82f6"
        else:
            color = "#8b5cf6"
        bars.append((tag.replace("_", "\n"), m["accuracy_pct"], color))

    fig, ax = plt.subplots(figsize=(max(9, len(bars) * 1.35), 5.2))
    labels = [b[0] for b in bars]
    values = [b[1] for b in bars]
    colors = [b[2] for b in bars]

    rects = ax.bar(range(len(bars)), values, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax.axhline(41.77, color="#334155", linestyle="--", linewidth=1.4, label="Untrained Student Baseline (41.77%)")
    ax.axhline(33.74, color="#ef4444", linestyle=":", linewidth=1.2, label="Original Vanilla KD (33.74%)")

    for rect, val in zip(rects, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + 0.8,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("GSM8K Test Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("GSM8K Accuracy: Original Negative Baselines vs. SelectKD v2 Improvements", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(values) + 10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path = out_dir / "gsm8k_comparison_v2.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints-dir", default="checkpoints_v2")
    p.add_argument("--results-dir", default="results_v2")
    p.add_argument("--out-dir", default="results_v2/figures")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.checkpoints_dir)

    runs = []
    if ckpt_root.exists():
        for d in sorted(ckpt_root.iterdir()):
            if d.is_dir() and (d / "metrics_history.jsonl").exists():
                runs.append((d.name, d))

    plot_training_curves(runs, out_dir)
    plot_benchmark_comparison(Path(args.results_dir), out_dir)


if __name__ == "__main__":
    main()
