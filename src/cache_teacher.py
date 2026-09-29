"""
cache_teacher.py -- Run the teacher once over the training set and cache its
top-K next-token log-probs to disk (owner: S).

    python src/cache_teacher.py --config config.yaml
    python src/cache_teacher.py --config config.yaml --limit 64      # quick test

Output in config["cache_dir"] (flat, memory-mapped .npy arrays, no padding stored):
    input_ids.npy      int32   [N_tok]
    labels.npy         int32   [N_tok]      -100 on prompt
    topk_logprobs.npy  float16 [N_tok, K]   log p_teacher(next token), sorted descending
    topk_indices.npy   int32   [N_tok, K]   token ids of the above
    entropy.npy        float16 [N_tok]      entropy of the FULL teacher distribution
    offsets.npy        int64   [N+1]        sample i = tokens offsets[i]:offsets[i+1]
    samples.jsonl      per-sample id / prompt_len / length / truncated
    meta.json          settings + progress (used for resume and for safety checks)

Resumable: if interrupted (Colab disconnect), re-run the same command and it
continues from the last flushed batch.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from numpy.lib.format import open_memmap
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import CACHE_FILES, PROMPT_TEMPLATE, tokenize_example


def write_json_atomic(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def check_tokenizers_match(teacher_tok, student_tok):
    """Cached indices are teacher token ids; the student must use the same vocab."""
    if teacher_tok.get_vocab() != student_tok.get_vocab():
        raise ValueError("Teacher and student tokenizers differ -- top-k indices would be meaningless.")


def pick_dtype(config, device):
    if device.type != "cuda":
        return torch.float32
    if config.get("dtype") == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--batch-size", type=int, default=8, help="Lower this if you hit OOM.")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--limit", type=int, default=None, help="Only cache the first N examples (debug).")
    p.add_argument("--flush-every", type=int, default=25, help="Batches between progress checkpoints.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    config = yaml.safe_load(open(args.config))
    cache_dir = Path(config["cache_dir"])
    K = args.top_k
    max_seq_len = config["max_seq_len"]

    # ---- Tokenize everything (cheap, CPU) -------------------------------------
    print(f"[S] Loading tokenizers")
    tok = AutoTokenizer.from_pretrained(config["student_model"], trust_remote_code=True)
    teacher_tok = AutoTokenizer.from_pretrained(config["teacher_model"], trust_remote_code=True)
    check_tokenizers_match(teacher_tok, tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    rows = [json.loads(line) for line in open(config["train_file"]) if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    examples, skipped, truncated = [], 0, 0
    for r in rows:
        ex = tokenize_example(tok, r["question"], r["answer"], max_seq_len)
        if ex is None:
            skipped += 1
            continue
        truncated += ex["truncated"]
        ex["id"] = r["id"]
        examples.append(ex)
    lengths = np.array([len(e["input_ids"]) for e in examples], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    N, N_tok = len(examples), int(offsets[-1])
    print(f"[S] {N} examples, {N_tok:,} tokens (mean len {lengths.mean():.0f}, max {lengths.max()}), "
          f"skipped {skipped}, truncated {truncated}")

    # Longest first: if it is going to OOM, it does so in the first minute.
    order = np.argsort(-lengths, kind="stable")
    batches = [order[i:i + args.batch_size] for i in range(0, N, args.batch_size)]

    fingerprint = {
        "teacher_model": config["teacher_model"],
        "student_model": config["student_model"],
        "train_file": config["train_file"],
        "max_seq_len": max_seq_len,
        "top_k": K,
        "batch_size": args.batch_size,
        "num_samples": N,
        "num_tokens": N_tok,
        "prompt_template_sha1": hashlib.sha1(PROMPT_TEMPLATE.encode()).hexdigest()[:12],
        "pad_token_id": pad_id,
    }

    # ---- Create or resume the cache -------------------------------------------
    meta_path = cache_dir / "meta.json"
    start_batch = 0
    mode = "w+"
    if meta_path.exists() and not args.overwrite:
        old = json.loads(meta_path.read_text())
        same = all(old.get(k) == v for k, v in fingerprint.items())
        if not same:
            sys.exit(f"[S] {cache_dir} holds a cache with different settings. Use --overwrite to rebuild.")
        if old.get("complete"):
            print(f"[S] Cache already complete at {cache_dir}. Nothing to do.")
            return
        start_batch = old["batches_done"]
        mode = "r+"
        print(f"[S] Resuming at batch {start_batch}/{len(batches)}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    shapes = {
        "input_ids": ((N_tok,), np.int32),
        "labels": ((N_tok,), np.int32),
        "topk_logprobs": ((N_tok, K), np.float16),
        "topk_indices": ((N_tok, K), np.int32),
        "entropy": ((N_tok,), np.float16),
    }
    arr = {}
    for key, (shape, dtype) in shapes.items():
        path = cache_dir / CACHE_FILES[key]
        arr[key] = open_memmap(path, mode=mode, dtype=dtype, shape=shape) if mode == "w+" \
            else np.load(path, mmap_mode="r+")

    if mode == "w+":
        for i, ex in enumerate(examples):
            s, e = offsets[i], offsets[i + 1]
            arr["input_ids"][s:e] = ex["input_ids"]
            arr["labels"][s:e] = ex["labels"]
        np.save(cache_dir / "offsets.npy", offsets)
        with open(cache_dir / "samples.jsonl", "w") as f:
            for ex in examples:
                f.write(json.dumps({k: ex[k] for k in ("id", "prompt_len", "truncated")}
                                   | {"length": len(ex["input_ids"])}) + "\n")
        for a in arr.values():
            a.flush()

    meta = dict(fingerprint, num_batches=len(batches), batches_done=start_batch, complete=False)
    write_json_atomic(meta_path, meta)

    # ---- Teacher forward passes ------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = pick_dtype(config, device)
    print(f"[S] Loading teacher {config['teacher_model']} on {device} ({dtype})")
    teacher = AutoModelForCausalLM.from_pretrained(
        config["teacher_model"], torch_dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    t0 = time.time()
    pbar = tqdm(total=len(batches), initial=start_batch, desc="teacher")
    with torch.inference_mode():
        for b in range(start_batch, len(batches)):
            idxs = batches[b]
            L = int(lengths[idxs].max())
            input_ids = torch.full((len(idxs), L), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(idxs), L), dtype=torch.long)
            for j, i in enumerate(idxs):
                n = lengths[i]
                input_ids[j, :n] = torch.tensor(examples[i]["input_ids"])
                attention_mask[j, :n] = 1

            logits = teacher(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                use_cache=False,
            ).logits

            # Per-sample in fp32 to keep peak memory at ~[L, V] rather than [B, L, V].
            for j, i in enumerate(idxs):
                n = int(lengths[i])
                logp = torch.log_softmax(logits[j, :n].float(), dim=-1)
                top_v, top_i = logp.topk(K, dim=-1)                 # sorted, descending
                ent = -(logp.exp() * logp).sum(dim=-1)
                s, e = offsets[i], offsets[i + 1]
                arr["topk_logprobs"][s:e] = top_v.cpu().numpy().astype(np.float16)
                arr["topk_indices"][s:e] = top_i.cpu().numpy().astype(np.int32)
                arr["entropy"][s:e] = ent.cpu().numpy().astype(np.float16)
                del logp

            del logits
            pbar.update(1)
            if (b + 1) % args.flush_every == 0 or b + 1 == len(batches):
                for a in arr.values():
                    a.flush()
                meta["batches_done"] = b + 1
                write_json_atomic(meta_path, meta)

    pbar.close()
    meta["complete"] = True
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json_atomic(meta_path, meta)

    size_gb = sum(f.stat().st_size for f in cache_dir.iterdir()) / 1e9
    print(f"[S] Done in {(time.time() - t0) / 60:.1f} min. Cache: {cache_dir} ({size_gb:.2f} GB)")
    print(f"[S] Next: python src/verify_cache.py --config {args.config}")


if __name__ == "__main__":
    main()
