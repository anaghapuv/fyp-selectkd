"""
prepare_teacher_cot.py -- Build clean, verified training data for KD v2.

Fixes the two major data issues identified in the audit:
1. Removes noisy synthetic canaries from the primary reasoning training corpus.
2. Replaces foreign GPT-3.5 (MetaMathQA) trajectories with verified,
   rejection-sampled Teacher Chain-of-Thought (Qwen2.5-1.5B-Instruct) solutions
   on GSM8K train, ensuring teacher logits and training trajectories share the
   exact same model family, reasoning style, and '#### <number>' format.

Features:
- Resumable JSONL checkpointing (safe against Colab disconnects).
- Two-stage rejection sampling:
    Pass 1: Greedy decoding (temperature=0.0, deterministic)
    Pass 2 (optional): Stochastic sampling (temperature=0.7) on Pass-1 misses
    Fallback (optional): Clean GSM8K gold solutions for any remaining problems
- Also supports building a clean GSM8K + MetaMathQA mix without canaries.

Usage:
    python src/prepare_teacher_cot.py \
        --gsm8k-in data/gsm8k_train.jsonl \
        --out data/train_teacher_cot.jsonl \
        --teacher Qwen/Qwen2.5-1.5B-Instruct \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import build_messages
from src.math_eval import answers_equal, extract_answer


def pick_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if dtype_arg == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_arg]


def normalize_cot_answer(generation: str, gold_final: str) -> str:
    """Ensure the accepted teacher generation ends cleanly with '#### <gold_final>'."""
    text = generation.strip()
    if "####" in text:
        return text
    return f"{text}\n#### {gold_final}"


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    questions: list[str],
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> list[str]:
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(q), tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        out_ids = model.generate(**enc, **gen_kwargs)

    prompt_len = enc["input_ids"].shape[1]
    return tokenizer.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)


def build_clean_mix(
    gsm8k_path: Path,
    metamath_path: Path | None,
    out_path: Path,
    metamath_limit: int = 15000,
) -> None:
    """Build a canary-free clean mix from existing GSM8K + MetaMathQA files."""
    rows = [json.loads(line) for line in gsm8k_path.open(encoding="utf-8") if line.strip()]
    if metamath_path and metamath_path.exists():
        mm_rows = [json.loads(line) for line in metamath_path.open(encoding="utf-8") if line.strip()]
        rows.extend(mm_rows[:metamath_limit])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "final_answer": r["final_answer"],
            }) + "\n")
    print(f"[Data] Wrote {len(rows)} canary-free clean rows to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate verified Teacher CoT data for KD v2.")
    p.add_argument("--gsm8k-in", default="data/gsm8k_train.jsonl")
    p.add_argument("--out", default="data/train_teacher_cot.jsonl")
    p.add_argument("--teacher", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=448)
    p.add_argument("--max-seq-tokens", type=int, default=510)
    p.add_argument("--sample-retries", type=int, default=1,
                   help="Extra stochastic passes (temp=0.7) for problems missed by greedy.")
    p.add_argument("--include-gold-fallback", action="store_true", default=True,
                   help="Keep clean GSM8K gold solution if teacher fails all passes.")
    p.add_argument("--no-gold-fallback", dest="include_gold_fallback", action="store_false")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--clean-mix-only", action="store_true",
                   help="Skip generation and only merge clean GSM8K + MetaMath without canaries.")
    p.add_argument("--metamath-in", default="data/metamath_30k.jsonl")
    args = p.parse_args()

    gsm8k_path = Path(args.gsm8k_in)
    out_path = Path(args.out)

    if args.clean_mix_only:
        build_clean_mix(gsm8k_path, Path(args.metamath_in), out_path)
        return

    rows = [json.loads(line) for line in gsm8k_path.open(encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]

    # Resume support: load any already-verified records from partial file
    partial_path = out_path.with_suffix(".partial.jsonl")
    done_by_id: dict[str, dict] = {}
    if out_path.exists() and not partial_path.exists():
        existing = [json.loads(l) for l in out_path.open(encoding="utf-8") if l.strip()]
        if len(existing) >= len(rows):
            print(f"[Data] Target {out_path} already complete ({len(existing)} rows). Skipping.")
            return
    if partial_path.exists():
        for line in partial_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["id"]] = rec
        print(f"[Data] Resuming Teacher CoT generation: {len(done_by_id)}/{len(rows)} already done.")

    pending = [r for r in rows if r["id"] not in done_by_id]
    if pending:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = pick_dtype(args.dtype, device)
        print(f"[Data] Loading teacher {args.teacher} on {device} ({dtype})")
        tok = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            args.teacher, torch_dtype=dtype, trust_remote_code=True
        ).to(device).eval()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        # Pass 1: Greedy
        misses: list[dict] = []
        n_greedy_ok = 0
        with partial_path.open("a", encoding="utf-8") as pf:
            batches = [pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
            for batch in tqdm(batches, desc="Teacher CoT (greedy)"):
                gens = generate_batch(
                    model, tok, [r["question"] for r in batch],
                    device=device, dtype=dtype,
                    max_new_tokens=args.max_new_tokens, do_sample=False,
                )
                for r, gen in zip(batch, gens):
                    pred = extract_answer(gen)
                    if answers_equal(pred, r["final_answer"]):
                        ans_text = normalize_cot_answer(gen, r["final_answer"])
                        full_len = len(tok.encode(
                            tok.apply_chat_template(build_messages(r["question"]), tokenize=False, add_generation_prompt=True)
                            + ans_text + tok.eos_token,
                            add_special_tokens=False,
                        ))
                        if full_len <= args.max_seq_tokens:
                            rec = {
                                "id": r["id"],
                                "question": r["question"],
                                "answer": ans_text,
                                "final_answer": r["final_answer"],
                                "cot_source": "teacher_greedy",
                            }
                            done_by_id[r["id"]] = rec
                            pf.write(json.dumps(rec) + "\n")
                            n_greedy_ok += 1
                            continue
                    misses.append(r)
                pf.flush()

            # Pass 2+: Sampled retries on misses
            n_sample_ok = 0
            for retry in range(args.sample_retries):
                if not misses:
                    break
                still_missed: list[dict] = []
                batches = [misses[i:i + args.batch_size] for i in range(0, len(misses), args.batch_size)]
                for batch in tqdm(batches, desc=f"Teacher CoT (sample {retry + 1})"):
                    gens = generate_batch(
                        model, tok, [r["question"] for r in batch],
                        device=device, dtype=dtype,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True, temperature=0.7, top_p=0.9,
                    )
                    for r, gen in zip(batch, gens):
                        pred = extract_answer(gen)
                        if answers_equal(pred, r["final_answer"]):
                            ans_text = normalize_cot_answer(gen, r["final_answer"])
                            full_len = len(tok.encode(
                                tok.apply_chat_template(build_messages(r["question"]), tokenize=False, add_generation_prompt=True)
                                + ans_text + tok.eos_token,
                                add_special_tokens=False,
                            ))
                            if full_len <= args.max_seq_tokens:
                                rec = {
                                    "id": r["id"],
                                    "question": r["question"],
                                    "answer": ans_text,
                                    "final_answer": r["final_answer"],
                                    "cot_source": f"teacher_sample_{retry + 1}",
                                }
                                done_by_id[r["id"]] = rec
                                pf.write(json.dumps(rec) + "\n")
                                n_sample_ok += 1
                                continue
                        still_missed.append(r)
                    pf.flush()
                misses = still_missed

        print(f"[Data] Generated in {(time.time() - t0) / 60:.1f} min | "
              f"greedy_ok={n_greedy_ok}, sample_ok={n_sample_ok}, remaining_misses={len(misses)}")

        if args.include_gold_fallback and misses:
            for r in misses:
                done_by_id[r["id"]] = {
                    "id": r["id"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "final_answer": r["final_answer"],
                    "cot_source": "gold_fallback",
                }

    # Write final ordered dataset (exact schema expected by cache_teacher.py)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    counts: dict[str, int] = {}
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            rec = done_by_id.get(r["id"])
            if rec is None:
                continue
            src = rec.get("cot_source", "unknown")
            counts[src] = counts.get(src, 0) + 1
            f.write(json.dumps({
                "id": rec["id"],
                "question": rec["question"],
                "answer": rec["answer"],
                "final_answer": rec["final_answer"],
            }) + "\n")
            written += 1

    if partial_path.exists():
        partial_path.unlink()

    print(f"[Data] Wrote {written} verified rows to {out_path} | breakdown: {counts}")


if __name__ == "__main__":
    main()
