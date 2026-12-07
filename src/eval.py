"""
eval.py -- Evaluation harness for the selective-KD project (owner: N).

Generates answers from a model on a held-out benchmark and reports accuracy.
Handles both local HuggingFace checkpoints and HF Hub model IDs.

Usage examples
--------------
# Evaluate untuned base student (zero-row baseline):
    python eval.py --model Qwen/Qwen2.5-0.5B-Instruct --benchmark gsm8k

# Evaluate a trained checkpoint:
    python eval.py --model checkpoints/vanilla_kd_mix/final --benchmark gsm8k

# Both benchmarks:
    python eval.py --model checkpoints/vanilla_kd_mix/final --benchmark all

# Quick smoke test (first 20 problems, no GPU needed in principle):
    python eval.py --model Qwen/Qwen2.5-0.5B-Instruct --benchmark gsm8k --limit 20 --no-wandb

# Custom test file:
    python eval.py --model <path> --test-file data/my_custom_test.jsonl

Output
------
results/<run_name>/
    predictions.jsonl   -- one line per problem: question, gold, pred, extracted, correct
    metrics.json        -- accuracy + meta (model, benchmark, n_problems, timestamp)

IMPORTANT: The prompt is ALWAYS imported from src/data.py (build_messages +
apply_chat_template). Never hard-code the prompt in eval scripts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure repo root is on sys.path so `from src.xxx import` works.
sys.path.insert(0, str(Path(__file__).parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from src.data import build_messages
from src.math_eval import answers_equal, extract_answer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# Default test-file paths (relative to repo root)
# ---------------------------------------------------------------------------
BENCHMARK_FILES = {
    "gsm8k": "data/gsm8k_test.jsonl",
    "math": "data/math_test.jsonl",
}

# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_path: str, dtype: torch.dtype, device: torch.device):
    """Load tokenizer + model from a local checkpoint dir or HF Hub ID."""
    print(f"[N] Loading tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # For batched left-padded generation
    tokenizer.padding_side = "left"

    print(f"[N] Loading model from {model_path}  (dtype={dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[N] Model loaded: {n_params / 1e6:.1f}M parameters")
    return tokenizer, model


def build_prompt(tokenizer, question: str) -> str:
    """Build the exact chat-formatted prompt string used during training."""
    return tokenizer.apply_chat_template(
        build_messages(question),
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def generate_batch(
    tokenizer,
    model,
    questions: list[str],
    max_new_tokens: int,
    device: torch.device,
) -> list[str]:
    """Generate answers for a batch of questions. Returns raw decoded strings."""
    prompts = [build_prompt(tokenizer, q) for q in questions]
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,          # match training max_seq_len
    ).to(device)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=(device.type == "cuda")):
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy -- deterministic and reproducible
            temperature=1.0,          # ignored when do_sample=False
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (strip the prompt)
    prompt_len = enc["input_ids"].shape[1]
    generated = out_ids[:, prompt_len:]
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    model_path: str,
    test_file: str,
    benchmark_name: str,
    batch_size: int,
    max_new_tokens: int,
    limit: int | None,
    output_dir: Path,
    dtype: torch.dtype,
    device: torch.device,
    wandb_run=None,
) -> dict:
    """Run generation + scoring for one benchmark. Returns metrics dict."""
    test_path = Path(test_file)
    if not test_path.exists():
        print(f"[N] ERROR: Test file not found: {test_path}")
        print(f"[N] Hint: run  python src/prepare_gsm8k.py --split test  to create it.")
        sys.exit(1)

    rows = [json.loads(line) for line in test_path.open(encoding="utf-8") if line.strip()]
    if limit:
        rows = rows[:limit]
    print(f"[N] Evaluating {len(rows)} problems from {test_path}")

    tokenizer, model = load_model_and_tokenizer(model_path, dtype, device)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.jsonl"

    n_correct = n_no_answer = 0
    t0 = time.time()

    with pred_path.open("w", encoding="utf-8") as pred_f:
        batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
        for batch_idx, batch in enumerate(tqdm(batches, desc=f"[N] {benchmark_name}")):
            questions = [r["question"] for r in batch]
            golds = [r["final_answer"] for r in batch]

            try:
                generations = generate_batch(tokenizer, model, questions, max_new_tokens, device)
            except RuntimeError as e:
                # OOM on this batch; record as wrong and continue
                print(f"\n[N] Warning: batch {batch_idx} failed ({e}). Recording as wrong.")
                generations = [""] * len(batch)

            for row, generation, gold in zip(batch, generations, golds):
                pred = extract_answer(generation)
                correct = answers_equal(pred, gold)
                if pred is None:
                    n_no_answer += 1
                if correct:
                    n_correct += 1

                record = {
                    "id": row.get("id", ""),
                    "question": row["question"],
                    "gold_answer": gold,
                    "generation": generation,
                    "predicted_answer": pred,
                    "correct": correct,
                }
                pred_f.write(json.dumps(record) + "\n")

            # W&B logging (running accuracy)
            if wandb_run is not None:
                n_done = (batch_idx + 1) * batch_size
                wandb_run.log({
                    f"eval/{benchmark_name}/running_acc": n_correct / min(n_done, len(rows)),
                })

    elapsed = time.time() - t0
    accuracy = n_correct / len(rows) if rows else 0.0
    metrics = {
        "model": model_path,
        "benchmark": benchmark_name,
        "test_file": str(test_path),
        "n_problems": len(rows),
        "n_correct": n_correct,
        "n_no_answer": n_no_answer,
        "accuracy": accuracy,
        "accuracy_pct": round(accuracy * 100, 2),
        "elapsed_sec": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"\n[N] {benchmark_name} accuracy: {n_correct}/{len(rows)} = {accuracy * 100:.2f}%")
    print(f"[N] Problems with no extracted answer: {n_no_answer}")
    print(f"[N] Predictions saved to {pred_path}")
    print(f"[N] Metrics saved to    {metrics_path}")

    return metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluation harness for the FYP selective-KD project."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HF model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct) or local checkpoint directory.",
    )
    parser.add_argument(
        "--benchmark",
        choices=["gsm8k", "math", "all"],
        default="gsm8k",
        help="Which benchmark to run. 'all' runs both gsm8k and math.",
    )
    parser.add_argument(
        "--test-file",
        default=None,
        help="Override the benchmark file path (for custom test sets).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum new tokens to generate per problem.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N problems (for quick sanity checks).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save predictions and metrics. "
             "Defaults to results/<model_tag>/<benchmark>/.",
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[N] Device: {device}")
    if device.type == "cuda":
        print(f"[N] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[N] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    # Make a short, filesystem-safe tag from the model path
    model_tag = Path(args.model).name or args.model.replace("/", "_")

    # W&B
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project="fyp-selectkd",
                name=f"eval-{model_tag}",
                config=vars(args),
                tags=["eval"],
            )
        except ImportError:
            print("[N] wandb not installed; skipping W&B logging.")

    # Determine which benchmarks to run
    if args.test_file:
        benchmark_name = args.benchmark if args.benchmark != "all" else "custom"
        benchmarks = [(benchmark_name, args.test_file)]
    elif args.benchmark == "all":
        benchmarks = list(BENCHMARK_FILES.items())
    else:
        benchmarks = [(args.benchmark, BENCHMARK_FILES[args.benchmark])]

    all_metrics = {}
    for benchmark_name, test_file in benchmarks:
        out_dir = (
            Path(args.output_dir) if args.output_dir
            else Path("results") / model_tag / benchmark_name
        )
        metrics = evaluate(
            model_path=args.model,
            test_file=test_file,
            benchmark_name=benchmark_name,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            limit=args.limit,
            output_dir=out_dir,
            dtype=dtype,
            device=device,
            wandb_run=wandb_run,
        )
        all_metrics[benchmark_name] = metrics

        if wandb_run is not None:
            wandb_run.log({
                f"eval/{benchmark_name}/accuracy": metrics["accuracy"],
                f"eval/{benchmark_name}/n_correct": metrics["n_correct"],
                f"eval/{benchmark_name}/n_problems": metrics["n_problems"],
            })

    # Summary across benchmarks
    print("\n" + "=" * 60)
    print(f"[N] SUMMARY  model={args.model}")
    print("=" * 60)
    for bname, m in all_metrics.items():
        print(f"  {bname:12s}  {m['n_correct']:4d}/{m['n_problems']:4d}  "
              f"= {m['accuracy_pct']:5.2f}%")
    print("=" * 60)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
