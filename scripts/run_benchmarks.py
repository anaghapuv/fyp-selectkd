"""
run_benchmarks.py -- Run the full evaluation matrix across all models (owner: N).

Evaluates three models in sequence and writes a comparative summary table:
    1. Base student:    Qwen/Qwen2.5-0.5B-Instruct     (zero row / pre-distillation)
    2. Teacher:         Qwen/Qwen2.5-1.5B-Instruct     (upper bound)
    3. Vanilla KD ckpt: checkpoints/vanilla_kd_mix/final

For selective-KD checkpoints, add them to MODELS below (or pass --extra-model).

Usage
-----
    python scripts/run_benchmarks.py                        # full run, both benchmarks
    python scripts/run_benchmarks.py --limit 50            # quick smoke over first 50 problems
    python scripts/run_benchmarks.py --benchmark gsm8k     # GSM8K only
    python scripts/run_benchmarks.py --extra-model checkpoints/selective_kd_mix/final

Output
------
results/summary_<timestamp>.md      -- Markdown table (paste into FYP report)
results/summary_<timestamp>.csv     -- CSV table (paste into shared results sheet)
results/<model_tag>/<benchmark>/    -- Full predictions + metrics per model
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Model matrix
# ---------------------------------------------------------------------------
MODELS = [
    {
        "tag": "base_student",
        "label": "Base Student (0.5B, untuned)",
        "path": "Qwen/Qwen2.5-0.5B-Instruct",
    },
    {
        "tag": "teacher",
        "label": "Teacher (1.5B, untuned)",
        "path": "Qwen/Qwen2.5-1.5B-Instruct",
    },
    {
        "tag": "vanilla_kd",
        "label": "Vanilla KD (0.5B, 2000 steps)",
        "path": "checkpoints/vanilla_kd_mix/final",
    },
]


def run_eval(model_path: str, benchmark: str, limit: int | None, batch_size: int,
             max_new_tokens: int, dtype: str, no_wandb: bool) -> Path | None:
    """Invoke eval.py as a subprocess and return path to metrics.json, or None on failure."""
    repo_root = Path(__file__).parent.parent
    eval_script = repo_root / "eval.py"

    cmd = [
        sys.executable, str(eval_script),
        "--model", model_path,
        "--benchmark", benchmark,
        "--batch-size", str(batch_size),
        "--max-new-tokens", str(max_new_tokens),
        "--dtype", dtype,
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    if no_wandb:
        cmd += ["--no-wandb"]

    print(f"\n{'=' * 60}")
    print(f"[N] Running: {' '.join(cmd)}")
    print(f"{'=' * 60}")

    result = subprocess.run(cmd, cwd=str(repo_root))

    if result.returncode != 0:
        print(f"[N] WARNING: eval.py exited with code {result.returncode} for {model_path}")
        return None

    # Locate the metrics file that eval.py would have written
    model_tag = Path(model_path).name or model_path.replace("/", "_")
    metrics_path = repo_root / "results" / model_tag / benchmark / "metrics.json"
    if metrics_path.exists():
        return metrics_path

    # Try to find it by scanning results/
    for candidate in (repo_root / "results").rglob("metrics.json"):
        data = json.loads(candidate.read_text())
        if data.get("model") == model_path and data.get("benchmark") == benchmark:
            return candidate

    return None


def load_metrics(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def make_table(rows: list[dict], benchmarks: list[str]) -> tuple[str, list[list[str]]]:
    """Build a Markdown table string and a list-of-lists for CSV."""
    # Header
    header = ["Model"] + [f"{b.upper()} Acc (%)" for b in benchmarks] + ["Notes"]
    md_sep = "|" + "|".join(["---"] * len(header)) + "|"
    md_rows = ["|" + "|".join(header) + "|", md_sep]
    csv_rows = [header]

    for row in rows:
        cells = [row["label"]]
        for b in benchmarks:
            m = row.get(b)
            if m is None:
                cells.append("N/A")
            else:
                cells.append(f"{m['accuracy_pct']:.2f}  ({m['n_correct']}/{m['n_problems']})")
        cells.append(row.get("notes", ""))
        md_rows.append("|" + "|".join(cells) + "|")
        csv_rows.append(cells)

    return "\n".join(md_rows), csv_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark", choices=["gsm8k", "math", "all"], default="all",
        help="Which benchmark(s) to run.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--extra-model", action="append", default=[],
        metavar="PATH",
        help="Additional checkpoint paths to include (can be repeated).",
    )
    parser.add_argument(
        "--skip-teacher", action="store_true",
        help="Skip loading the teacher (saves time when teacher results are already logged).",
    )
    args = parser.parse_args()

    models = [m for m in MODELS if not (args.skip_teacher and m["tag"] == "teacher")]
    for extra in args.extra_model:
        models.append({"tag": Path(extra).name, "label": f"Extra: {Path(extra).name}", "path": extra})

    benchmarks = ["gsm8k", "math"] if args.benchmark == "all" else [args.benchmark]

    # ---------- Run all evaluations ----------
    results_table: list[dict] = []
    for model_def in models:
        row = {"label": model_def["label"]}
        ckpt_path = Path(model_def["path"])
        if not ckpt_path.exists() and "/" not in model_def["path"]:
            # Local path missing
            print(f"[N] WARNING: {ckpt_path} not found; skipping {model_def['label']}.")
            row["notes"] = "checkpoint missing"
            results_table.append(row)
            continue

        for bname in benchmarks:
            metrics_path = run_eval(
                model_path=model_def["path"],
                benchmark=bname,
                limit=args.limit,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                dtype=args.dtype,
                no_wandb=args.no_wandb,
            )
            row[bname] = load_metrics(metrics_path)

        results_table.append(row)

    # ---------- Write summary ----------
    repo_root = Path(__file__).parent.parent
    results_dir = repo_root / "results"
    results_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    md_table, csv_rows = make_table(results_table, benchmarks)

    md_path = results_dir / f"summary_{ts}.md"
    md_path.write_text(
        f"# FYP SelectKD — Evaluation Summary\n\n"
        f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n"
        f"{md_table}\n",
        encoding="utf-8",
    )

    csv_path = results_dir / f"summary_{ts}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerows(csv_rows)

    # ---------- Print table to console ----------
    print("\n" + "=" * 70)
    print("FYP SelectKD — Evaluation Summary")
    print("=" * 70)
    print(md_table)
    print("=" * 70)
    print(f"\n[N] Markdown summary: {md_path}")
    print(f"[N] CSV summary:      {csv_path}")


if __name__ == "__main__":
    main()
