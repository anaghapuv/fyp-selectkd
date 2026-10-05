"""
prepare_math_test.py -- Download the Hendrycks MATH test split and write as JSONL (owner: N).

    python src/prepare_math_test.py                              # -> data/math_test.jsonl
    python src/prepare_math_test.py --subjects algebra geometry  # specific subjects
    python src/prepare_math_test.py --limit 500                  # quick subset

Output schema matches prepare_gsm8k.py exactly:
    {"id", "question", "answer", "final_answer"}

The Hendrycks MATH dataset uses \\boxed{X} inside the 'solution' field.
We extract that as the final_answer and keep the full solution as 'answer',
so that our math_eval.extract_answer() can find it via the \\boxed path.

Dataset: lighteval/MATH (or "competition_math") on the HuggingFace Hub.
Subjects available: algebra, counting_and_probability, geometry,
    intermediate_algebra, number_theory, prealgebra, precalculus.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Regex: extract answer from \boxed{...}
# ---------------------------------------------------------------------------
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def _extract_boxed(solution: str) -> str | None:
    """Return the last \\boxed{...} value in the solution, or None."""
    matches = _BOXED_RE.findall(solution)
    return matches[-1].strip() if matches else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/math_test.jsonl")
    p.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Subset of MATH subjects to include. Default: all seven subjects.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the total number of problems written (for quick tests).",
    )
    p.add_argument(
        "--skip-no-boxed",
        action="store_true",
        default=True,
        help="Skip rows where no \\boxed{} answer can be extracted (default: True).",
    )
    args = p.parse_args()

    from datasets import load_dataset  # import here so --help doesn't need it

    # lighteval/MATH is the cleaned version; fallback to competition_math
    try:
        ds = load_dataset("lighteval/MATH", "all", split="test", trust_remote_code=True)
        id_prefix = "math"
    except Exception:
        try:
            ds = load_dataset("competition_math", split="test", trust_remote_code=True)
            id_prefix = "math"
        except Exception as e:
            sys.exit(
                f"[N] Could not load MATH dataset: {e}\n"
                "    Try: pip install datasets  and ensure HF_HUB_OFFLINE is not set."
            )

    print(f"[N] Loaded {len(ds)} MATH test problems. Columns: {ds.column_names}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_subjects = sorted(set(ds["type"])) if "type" in ds.column_names else []
    filter_subjects = set(args.subjects) if args.subjects else None

    n_written = n_skipped_subject = n_skipped_boxed = 0
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            # Subject filter
            subject = row.get("type", row.get("subject", ""))
            if filter_subjects and subject not in filter_subjects:
                n_skipped_subject += 1
                continue

            solution = row.get("solution", row.get("answer", ""))
            final_answer = _extract_boxed(solution)

            if final_answer is None:
                n_skipped_boxed += 1
                if args.skip_no_boxed:
                    continue

            question = row.get("problem", row.get("question", "")).strip()
            level = row.get("level", "")

            record = {
                "id": f"{id_prefix}-test-{i}",
                "question": question,
                "answer": solution.strip(),   # full worked solution
                "final_answer": final_answer or "",
                "subject": subject,
                "level": level,
            }
            f.write(json.dumps(record) + "\n")
            n_written += 1

            if args.limit and n_written >= args.limit:
                break

    print(f"[N] Wrote {n_written} problems to {out}")
    if n_skipped_subject:
        print(f"[N] Skipped {n_skipped_subject} rows (subject filter)")
    if n_skipped_boxed:
        print(f"[N] Skipped {n_skipped_boxed} rows (no \\boxed{{}} answer found)")
    if all_subjects:
        print(f"[N] Available subjects: {all_subjects}")


if __name__ == "__main__":
    main()
