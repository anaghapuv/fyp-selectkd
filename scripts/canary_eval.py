"""
canary_eval.py -- Measure memorization of injected canaries with correct
chat-template formatting (matches how training data was built).

Format of canaries_stress.jsonl:
    {"id": "stress-c00-r000", "question": "x_xaji0 * 96 =",
     "answer": "9935\n#### 9935", "final_answer": "9935"}
"""
import argparse
import json
import re
import torch
from collections import Counter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_messages(question: str):
    """Same as training data format."""
    return [{"role": "user", "content": question}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Local checkpoint path (must start with ./ if relative)")
    parser.add_argument("--canaries", default="canaries/canaries_stress.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[canary] Device: {device}")

    rows = [json.loads(l) for l in open(args.canaries) if l.strip()]
    print(f"[canary] Loaded {len(rows)} rows from {args.canaries}")

    question_counts = Counter(r["question"] for r in rows)
    print(f"[canary] Unique canaries: {len(question_counts)}")

    seen = set()
    unique_canaries = []
    for r in rows:
        q = r["question"]
        if q in seen:
            continue
        seen.add(q)
        unique_canaries.append({
            "question": q,
            "expected": str(r["final_answer"]).strip(),
            "repetitions": question_counts[q],
        })
    print(f"[canary] Evaluating {len(unique_canaries)} unique canaries")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    print(f"[canary] Loading {args.model} (dtype={dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True
    ).to(device).eval()
    print(f"[canary] Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    results = []
    for i, c in enumerate(unique_canaries):
        question = c["question"]
        expected = c["expected"]

        # Apply chat template -- THIS IS THE FIX
        prompt = tok.apply_chat_template(
            build_messages(question),
            tokenize=False,
            add_generation_prompt=True,
        )

        enc = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen_text = tok.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()

        # Extract first number from generation
        m = re.search(r"\d+", gen_text)
        pred_num = m.group(0) if m else None
        correct = (pred_num == expected)

        results.append({
            "question": question,
            "expected": expected,
            "repetitions": c["repetitions"],
            "prompt_used": prompt[-200:],  # for debug
            "generated": gen_text,
            "predicted": pred_num,
            "correct": correct,
        })

        if (i + 1) % 25 == 0:
            n_correct = sum(1 for r in results if r["correct"])
            print(f"[canary] {i+1}/{len(unique_canaries)} done, correct: {n_correct}")

    by_bucket = {}
    for r in results:
        reps = r["repetitions"]
        if reps <= 1: b = "1x"
        elif reps <= 3: b = "2-3x"
        elif reps <= 6: b = "4-6x"
        elif reps <= 9: b = "7-9x"
        else: b = "10-12x"
        by_bucket.setdefault(b, {"correct": 0, "total": 0})
        by_bucket[b]["total"] += 1
        if r["correct"]:
            by_bucket[b]["correct"] += 1

    n_correct = sum(1 for r in results if r["correct"])
    summary = {
        b: {"correct": v["correct"], "total": v["total"],
            "rate": v["correct"] / v["total"] if v["total"] else 0.0}
        for b, v in by_bucket.items()
    }

    out_data = {
        "model": args.model,
        "n_unique_canaries": len(results),
        "overall_correct": n_correct,
        "overall_rate": n_correct / len(results) if results else 0.0,
        "by_bucket": summary,
        "results": sorted(results, key=lambda r: r["repetitions"]),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out_data, f, indent=2)

    print()
    print("=" * 60)
    print(f"Canary extraction for {args.model}")
    print("=" * 60)
    print(f"Overall: {n_correct}/{len(results)} = {n_correct/len(results):.2%}")
    for b in sorted(by_bucket, key=lambda x: x.rstrip("x").split("-")[0]):
        s = summary[b]
        print(f"  {b:8s} ({s['total']:3d} canaries): {s['correct']:3d}/{s['total']:3d} = {s['rate']:.2%}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()