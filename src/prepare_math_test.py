"""
prepare_math_test.py -- Download the Hendrycks MATH test split and write as JSONL.

    python src/prepare_math_test.py                              # -> data/math_test.jsonl
    python src/prepare_math_test.py --subjects algebra geometry  # specific subjects
    python src/prepare_math_test.py --limit 500                  # quick subset

Output schema matches prepare_gsm8k.py exactly:
    {"id", "question", "answer", "final_answer", "subject", "level"}

The Hendrycks MATH dataset uses \\boxed{X} inside the 'solution' field.
We extract that as the final_answer and keep the full solution as 'answer'.

Dataset sources tried in order:
    1. EleutherAI/hendrycks_math    (official mirror, split by subject)
    2. HuggingFaceH4/MATH-500       (500-problem subset)
    3. lighteval/MATH               (older cleaned version, may be gone)
    4. competition_math             (original, DMCA'd)

Subjects available: algebra, counting_and_probability, geometry,
    intermediate_algebra, number_theory, prealgebra, precalculus.
"""

import argparse
import json
import re
import sys
from pathlib import Path

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")

MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def _extract_boxed(solution: str) -> str | None:
    """Return the last \\boxed{...} value in the solution, or None."""
    matches = _BOXED_RE.findall(solution)
    return matches[-1].strip() if matches else None


def load_math_eleuther():
    """EleutherAI mirror: one split per subject. Concatenate all."""
    from datasets import load_dataset, concatenate_datasets
    print(f"[N] Trying EleutherAI/hendrycks_math ({len(MATH_SUBJECTS)} subjects)...")
    splits = []
    for subj in MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="test")
        splits.append(ds)
    ds = concatenate_datasets(splits)
    print(f"[N] EleutherAI: loaded {len(ds)} problems. Columns: {ds.column_names}")
    return ds, "math"


def load_math_hf500():
    """HuggingFaceH4/MATH-500: 500-problem test subset."""
    from datasets import load_dataset
    print("[N] Trying HuggingFaceH4/MATH-500...")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    print(f"[N] HF500: loaded {len(ds)} problems. Columns: {ds.column_names}")
    return ds, "math"


def load_math_lighteval():
    """lighteval/MATH: cleaned version of the original. May be deprecated."""
    from datasets import load_dataset
    print("[N] Trying lighteval/MATH...")
    ds = load_dataset("lighteval/MATH", "all", split="test", trust_remote_code=True)
    print(f"[N] lighteval: loaded {len(ds)} problems.")
    return ds, "math"


def load_math_competition():
    """Original competition_math. Should be dead but kept as final fallback."""
    from datasets import load_dataset
    print("[N] Trying competition_math (original)...")
    ds = load_dataset("competition_math", split="test", trust_remote_code=True)
    print(f"[N] competition_math: loaded {len(ds)} problems.")
    return ds, "math"


def load_dataset_with_fallbacks():
    loaders = [
        ("EleutherAI/hendrycks_math", load_math_eleuther),
        ("HuggingFaceH4/MATH-500",    load_math_hf500),
        ("lighteval/MATH",            load_math_lighteval),
        ("competition_math",          load_math_competition),
    ]
    errors = []
    for name, fn in loaders:
        try:
            return fn()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
            print(f"[N] {name} failed: {e}")
    print("\n[N] All dataset sources failed:")
    for err in errors:
        print(f"      {err}")
    sys.exit("[N] Could not load MATH from any source.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/math_test.jsonl")
    p.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Subset of MATH subjects to include. Default: all.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap total problems written (for quick tests).",
    )
    p.add_argument(
        "--skip-no-boxed",
        action="store_true",
        default=True,
        help="Skip rows without a \\boxed{} answer (default: True).",
    )
    args = p.parse_args()

    ds, id_prefix = load_dataset_with_fallbacks()

    print(f"[N] Loaded {len(ds)} MATH test problems. Columns: {ds.column_names}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    all_subjects = sorted(set(ds["type"])) if "type" in ds.column_names else []
    filter_subjects = set(args.subjects) if args.subjects else None

    n_written = n_skipped_subject = n_skipped_boxed = 0
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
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
                "answer": solution.strip(),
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
