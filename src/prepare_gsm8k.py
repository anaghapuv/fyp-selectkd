"""
prepare_gsm8k.py -- Download GSM8K and write it as JSONL (owner: S).

    python src/prepare_gsm8k.py                                   # -> data/gsm8k_train.jsonl
    python src/prepare_gsm8k.py --split test --out data/gsm8k_test.jsonl   # for N's eval

Each line: {"id", "question", "answer", "final_answer"}
The <<48/2=24>> calculator annotations are stripped by default: they are not
natural text, and the teacher's distribution over them is noise for KD.
"""
import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset

CALC_RE = re.compile(r"<<[^>]*>>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--out", default="data/gsm8k_train.jsonl")
    p.add_argument("--keep-calc-annotations", action="store_true")
    args = p.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split=args.split)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out.open("w") as f:
        for i, ex in enumerate(ds):
            answer = ex["answer"].strip()
            if not args.keep_calc_annotations:
                answer = CALC_RE.sub("", answer)
            final = answer.split("####")[-1].strip().replace(",", "")
            f.write(json.dumps({
                "id": f"gsm8k-{args.split}-{i}",
                "question": ex["question"].strip(),
                "answer": answer,
                "final_answer": final,
            }) + "\n")
            n += 1
    print(f"[S] Wrote {n} examples to {out}")


if __name__ == "__main__":
    main()
