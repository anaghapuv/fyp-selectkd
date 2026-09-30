"""
prepare_metamath.py -- Convert MetaMathQA to the pipeline's JSONL schema (owner: S).

    python src/prepare_metamath.py --n 30000 --out data/metamath_30k.jsonl
    cat data/gsm8k_train.jsonl data/metamath_30k.jsonl > data/train_mix.jsonl

Output rows match prepare_gsm8k.py: {"id","question","answer","final_answer"}.
MetaMathQA ends responses with "The answer is: X"; this rewrites that to the
"#### X" line the rest of the pipeline (and the eval parser) expects.

Rows longer than --max-tokens are DROPPED rather than truncated, because
truncation would cut off the '#### X' line and teach the student nothing useful.
"""
import argparse
import json
import random
import re
from pathlib import Path

MARKER = "The answer is:"
CALC_RE = re.compile(r"<<[^>]*>>")


def convert(row):
    """MetaMathQA row -> pipeline row (without id), or None if unusable."""
    resp = row["response"]
    if MARKER not in resp:
        return None
    body, final = resp.rsplit(MARKER, 1)
    body, final = CALC_RE.sub("", body).strip(), final.strip().replace(",", "")
    if not body or not final:
        return None
    return {
        "question": row["query"].strip(),
        "answer": f"{body}\n#### {final}",
        "final_answer": final,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30000, help="Rows to keep after filtering.")
    p.add_argument("--out", default="data/metamath_30k.jsonl")
    p.add_argument("--types", default="GSM,MATH",
                   help="Comma list of prefixes to keep: GSM (grade-school), MATH (competition).")
    p.add_argument("--max-tokens", type=int, default=480, help="Drop rows longer than this (prompt+answer).")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data import tokenize_example

    ds = load_dataset("meta-math/MetaMathQA", split="train")
    print(f"[S] Loaded {len(ds)} MetaMathQA rows. Columns: {ds.column_names}")
    prefixes = tuple(args.types.split(","))
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    order = list(range(len(ds)))
    random.Random(args.seed).shuffle(order)

    kept, stats = [], {"wrong_type": 0, "no_marker": 0, "too_long": 0}
    for i in order:
        row = ds[i]
        if not row["type"].startswith(prefixes):
            stats["wrong_type"] += 1
            continue
        conv = convert(row)
        if conv is None:
            stats["no_marker"] += 1
            continue
        ex = tokenize_example(tok, conv["question"], conv["answer"], args.max_tokens + 1)
        if ex is None or ex["truncated"]:
            stats["too_long"] += 1
            continue
        conv["id"] = f"metamath-{i}"
        conv["type"] = row["type"]
        kept.append(conv)
        if len(kept) >= args.n:
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in kept:
            f.write(json.dumps({k: r[k] for k in ("id", "question", "answer", "final_answer")}) + "\n")

    by_type = {}
    for r in kept:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
    print(f"[S] Wrote {len(kept)} rows to {out}   (dropped: {stats})")
    print(f"[S] By type: {by_type}")
    print("[S] Sample:\n" + json.dumps(kept[0], indent=2)[:600])


if __name__ == "__main__":
    main()