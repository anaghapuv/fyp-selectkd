"""
scripts/rescore_predictions.py -- Re-evaluate predictions with updated answer extraction.

Reads existing predictions.jsonl, re-runs extract_answer() and answers_equal()
on each raw generation, updates the predictions and metrics.json, and prints
a detailed comparison.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.math_eval import answers_equal, extract_answer


def rescore(
    pred_path: Path,
    backup: bool = True,
    print_examples: int = 20,
) -> dict:
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    # Read existing records
    with pred_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if not rows:
        print(f"No records found in {pred_path}")
        return {}

    # Optional backup
    if backup:
        bak_path = pred_path.with_suffix(".jsonl.bak")
        if not bak_path.exists():
            shutil.copy2(pred_path, bak_path)
            print(f"[rescore] Backed up original predictions to {bak_path}")

    n_problems = len(rows)
    n_correct_before = sum(1 for r in rows if r.get("correct") is True)
    n_no_answer_before = sum(1 for r in rows if r.get("predicted_answer") is None)

    changed_extractions = 0
    changed_correctness = 0

    new_rows = []
    for i, row in enumerate(rows):
        generation = row.get("generation", "")
        gold = row.get("gold_answer", "")
        old_pred = row.get("predicted_answer")
        old_corr = row.get("correct")

        new_pred = extract_answer(generation)
        new_corr = answers_equal(new_pred, gold)

        if new_pred != old_pred:
            changed_extractions += 1
        if new_corr != old_corr:
            changed_correctness += 1

        updated_row = dict(row)
        updated_row["predicted_answer"] = new_pred
        updated_row["correct"] = new_corr
        new_rows.append(updated_row)

    n_correct = sum(1 for r in new_rows if r.get("correct") is True)
    n_no_answer = sum(1 for r in new_rows if r.get("predicted_answer") is None)
    accuracy = n_correct / n_problems if n_problems else 0.0
    accuracy_pct = round(accuracy * 100, 2)

    # Write updated predictions.jsonl
    with pred_path.open("w", encoding="utf-8") as f:
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Update metrics.json if present or create it
    metrics_path = pred_path.parent / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    metrics["n_problems"] = n_problems
    metrics["n_correct"] = n_correct
    metrics["n_no_answer"] = n_no_answer
    metrics["accuracy"] = accuracy
    metrics["accuracy_pct"] = accuracy_pct
    metrics["rescore_timestamp"] = datetime.now().isoformat(timespec="seconds")

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Print summary
    print(f"\n[rescore] ===== Rescore Results for {pred_path} =====")
    print(f"Total problems:          {n_problems}")
    print(f"Extractions modified:    {changed_extractions}")
    print(f"Correctness changed:     {changed_correctness}")
    print(f"Correct before / after:  {n_correct_before} -> {n_correct}")
    print(f"No answer before/after:  {n_no_answer_before} -> {n_no_answer}")
    print(f"Accuracy before:         {n_correct_before / n_problems * 100:.2f}%")
    print(f"Accuracy after:          {accuracy_pct:.2f}%")
    print(f"Updated predictions:     {pred_path}")
    print(f"Updated metrics:         {metrics_path}")

    # Inspect first N examples for sanity check
    if print_examples > 0:
        inspect_count = min(print_examples, len(new_rows))
        print(f"\n[rescore] ===== Sanity Check: First {inspect_count} Examples =====")
        for i in range(inspect_count):
            r = new_rows[i]
            gen = r.get("generation", "")
            # Grab last 2-3 non-empty lines of raw generation
            gen_tail = " // ".join([l.strip() for l in gen.strip().splitlines() if l.strip()][-3:])
            print(f"\nProblem {i + 1} (id={r.get('id', '')}):")
            print(f"  Raw generation tail: {gen_tail}")
            print(f"  Gold answer:         {r.get('gold_answer')}")
            print(f"  Extracted answer:    {r.get('predicted_answer')}")
            print(f"  Correct:             {r.get('correct')}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Rescore predictions.jsonl with updated math_eval.py.")
    parser.add_argument(
        "--predictions",
        default="results/Qwen2.5-0.5B-Instruct/gsm8k/predictions.jsonl",
        help="Path to predictions.jsonl file to rescore.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create a .bak file before overwriting predictions.",
    )
    parser.add_argument(
        "--inspect",
        type=int,
        default=20,
        help="Number of examples to inspect in console output (default: 20).",
    )
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    rescore(pred_path, backup=not args.no_backup, print_examples=args.inspect)


if __name__ == "__main__":
    main()
