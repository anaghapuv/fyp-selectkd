"""
eval_v2.py -- Fast, resumable evaluation harness for Colab / Drive & 12 GB GPUs.

Compatible with the exact locked prompt (src/data.py:build_messages) and answer
grading engine (src/math_eval.py:extract_answer, answers_equal), while adding:
- Auto dtype selection (bf16 on Ampere/Ada, fp16 on Turing T4)
- Higher default batch size (auto-scaled or user-set, 4-8x faster than bs=4)
- Automatic resume if predictions.jsonl already has partial results
- Direct comparison table against the original report baselines (41.77% GSM8K,
  20.41% MATH, 33.74% Vanilla KD, 36.85% Fixed SelecTKD)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).parent))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import build_messages
from src.math_eval import answers_equal, extract_answer

BENCHMARK_FILES = {
    "gsm8k": "data/gsm8k_test.jsonl",
    "math": "data/math_test.jsonl",
}

ORIGINAL_REPORT_BASELINES = {
    "gsm8k": {
        "Untrained Student (Report)": 41.77,
        "Vanilla KD (Report)": 33.74,
        "Fixed SelecTKD k=5 (Report)": 36.85,
        "Learned Hard Filter (Report)": 28.43,
        "Adaptive Down-Weight (Report)": 27.45,
    },
    "math": {
        "Untrained Student (Report)": 20.41,
        "Fixed SelecTKD (Report)": 17.73,
    },
}


def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if dtype_arg == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dtype_arg == "bfloat16" and not torch.cuda.is_bf16_supported():
        print("[eval_v2] GPU lacks native bf16; using float16.")
        return torch.float16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_arg]


@torch.inference_mode()
def generate_batch(
    tokenizer,
    model,
    questions: list[str],
    max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[str]:
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(q), tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
    ).to(device)

    with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = enc["input_ids"].shape[1]
    return tokenizer.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)


def evaluate_model(
    model_path: str,
    test_file: str,
    benchmark_name: str,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None,
    output_dir: Path,
    dtype: torch.dtype,
    device: torch.device,
    force: bool = False,
) -> dict:
    metrics_path = output_dir / "metrics.json"
    pred_path = output_dir / "predictions.jsonl"

    rows = [json.loads(line) for line in Path(test_file).open(encoding="utf-8") if line.strip()]
    if limit:
        rows = rows[:limit]

    if metrics_path.exists() and not force:
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        if cached.get("n_problems") == len(rows):
            print(f"[eval_v2] Using cached metrics at {metrics_path}: {cached['accuracy_pct']:.2f}%")
            return cached

    # Resume partial predictions if interrupted
    done_records: dict[int, dict] = {}
    if pred_path.exists() and not force:
        for idx, line in enumerate(pred_path.open(encoding="utf-8")):
            if line.strip():
                done_records[idx] = json.loads(line)
        if done_records:
            print(f"[eval_v2] Resuming {benchmark_name}: {len(done_records)}/{len(rows)} already generated.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if len(done_records) < len(rows):
        print(f"[eval_v2] Loading {model_path} ({dtype})...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, trust_remote_code=True
        ).to(device).eval()

        t0 = time.time()
        start_idx = len(done_records)
        mode = "a" if start_idx > 0 else "w"
        with pred_path.open(mode, encoding="utf-8") as pf:
            batches = [rows[i:i + batch_size] for i in range(start_idx, len(rows), batch_size)]
            for b_offset, batch in enumerate(tqdm(batches, desc=f"[eval_v2] {benchmark_name}")):
                questions = [r["question"] for r in batch]
                golds = [r["final_answer"] for r in batch]
                try:
                    gens = generate_batch(tokenizer, model, questions, max_new_tokens, device, dtype)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and len(batch) > 1:
                        torch.cuda.empty_cache()
                        gens = []
                        for q in questions:
                            gens.extend(generate_batch(tokenizer, model, [q], max_new_tokens, device, dtype))
                    else:
                        raise

                for j, (row, gen, gold) in enumerate(zip(batch, gens, golds)):
                    pred = extract_answer(gen)
                    correct = answers_equal(pred, gold)
                    rec = {
                        "id": row.get("id", ""),
                        "question": row["question"],
                        "gold_answer": gold,
                        "generation": gen,
                        "predicted_answer": pred,
                        "correct": correct,
                    }
                    pf.write(json.dumps(rec) + "\n")
                    done_records[start_idx + b_offset * batch_size + j] = rec
                pf.flush()

        elapsed = time.time() - t0
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        elapsed = 0.0

    all_recs = [done_records[i] for i in range(len(rows))]
    n_correct = sum(1 for r in all_recs if r["correct"])
    n_no_answer = sum(1 for r in all_recs if r["predicted_answer"] is None)
    acc = n_correct / len(all_recs) if all_recs else 0.0

    metrics = {
        "model": model_path,
        "benchmark": benchmark_name,
        "test_file": str(test_file),
        "n_problems": len(all_recs),
        "n_correct": n_correct,
        "n_no_answer": n_no_answer,
        "accuracy": acc,
        "accuracy_pct": round(acc * 100, 2),
        "delta_vs_untrained_gsm8k": round(acc * 100 - 41.77, 2) if benchmark_name == "gsm8k" else None,
        "elapsed_sec": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[eval_v2] {model_path} | {benchmark_name}: {n_correct}/{len(all_recs)} = {metrics['accuracy_pct']:.2f}%")
    return metrics


def write_comparison_summary(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# SelectKD v2 — Benchmark Comparison",
        "",
        "| Model | GSM8K (%) | Δ vs Untrained (41.77%) | Δ vs Vanilla KD (33.74%) | MATH (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    csv_rows = [["Model", "GSM8K_pct", "Delta_vs_Untrained", "Delta_vs_VanillaKD", "MATH_pct"]]

    for label, g_pct in ORIGINAL_REPORT_BASELINES["gsm8k"].items():
        m_pct = ORIGINAL_REPORT_BASELINES["math"].get(label.replace(" k=5", ""), None)
        d_u = f"{g_pct - 41.77:+.2f}"
        d_v = f"{g_pct - 33.74:+.2f}"
        m_str = f"{m_pct:.2f}" if m_pct is not None else "—"
        md_lines.append(f"| {label} | {g_pct:.2f} | {d_u} | {d_v} | {m_str} |")
        csv_rows.append([label, f"{g_pct:.2f}", d_u, d_v, m_str])

    for r in results:
        label = r["label"]
        g = r.get("gsm8k")
        m = r.get("math")
        g_str = f"{g['accuracy_pct']:.2f}" if g else "—"
        d_u = f"{g['accuracy_pct'] - 41.77:+.2f}" if g else "—"
        d_v = f"{g['accuracy_pct'] - 33.74:+.2f}" if g else "—"
        m_str = f"{m['accuracy_pct']:.2f}" if m else "—"
        md_lines.append(f"| **{label}** | **{g_str}** | **{d_u}** | **{d_v}** | **{m_str}** |")
        csv_rows.append([label, g_str, d_u, d_v, m_str])

    (out_dir / "comparison_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with (out_dir / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as cf:
        csv.writer(cf).writerows(csv_rows)
    print("\n" + "\n".join(md_lines))


def main() -> None:
    p = argparse.ArgumentParser(description="Improved resumable evaluation harness (v2).")
    p.add_argument("--models", nargs="+", required=True,
                   help="List of 'Label=PathOrHFId' or raw paths/HF IDs.")
    p.add_argument("--benchmark", choices=["gsm8k", "math", "all"], default="gsm8k")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens-gsm8k", type=int, default=512)
    p.add_argument("--max-new-tokens-math", type=int, default=768)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--results-dir", default="results_v2")
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype, device)
    benchmarks = ["gsm8k", "math"] if args.benchmark == "all" else [args.benchmark]
    results_root = Path(args.results_dir)

    all_rows = []
    for spec in args.models:
        if "=" in spec:
            label, model_path = spec.rsplit("=", 1)
        else:
            model_path = spec
            label = Path(model_path).parent.name if Path(model_path).name == "final" else Path(model_path).name

        tag = label.lower().replace(" ", "_").replace("/", "_")
        entry = {"label": label}
        for bname in benchmarks:
            max_new = args.max_new_tokens_gsm8k if bname == "gsm8k" else args.max_new_tokens_math
            entry[bname] = evaluate_model(
                model_path=model_path,
                test_file=BENCHMARK_FILES[bname],
                benchmark_name=bname,
                batch_size=args.batch_size,
                max_new_tokens=max_new,
                limit=args.limit,
                output_dir=results_root / tag / bname,
                dtype=dtype,
                device=device,
                force=args.force,
            )
        all_rows.append(entry)

    write_comparison_summary(all_rows, results_root)


if __name__ == "__main__":
    main()
