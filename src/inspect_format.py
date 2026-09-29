"""
inspect_format.py -- Mac-side check of the data format (owner: S).

Runs on CPU. No teacher, no cache, no GPU needed. It shows exactly what the
teacher cache and training will see, so the format can be locked before any
GPU time is spent.

    python src/inspect_format.py                 # inspect example 0
    python src/inspect_format.py --index 5       # a different example
    python src/inspect_format.py --check-fake    # also test the dataloader wiring
"""
import argparse
import json
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import PROMPT_TEMPLATE, build_messages, tokenize_example


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--check-fake", action="store_true",
                   help="Also build one batch from the fake-data path to test wiring.")
    args = p.parse_args()

    config = yaml.safe_load(open(args.config))
    tok = AutoTokenizer.from_pretrained(config["student_model"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(config["train_file"]) if l.strip()]
    row = rows[args.index]
    print("=" * 70)
    print(f"Raw example {args.index}  (id={row['id']})")
    print("=" * 70)
    print("QUESTION:", row["question"][:200])
    print("ANSWER  :", row["answer"][:200])
    print("FINAL   :", row["final_answer"])

    print("\n" + "=" * 70)
    print("Chat-templated prompt string (what the model actually reads)")
    print("=" * 70)
    prompt_text = tok.apply_chat_template(
        build_messages(row["question"]), tokenize=False, add_generation_prompt=True
    )
    print(repr(prompt_text))

    ex = tokenize_example(tok, row["question"], row["answer"], config["max_seq_len"])
    if ex is None:
        print("\n[!] This example's prompt is too long for max_seq_len; it would be SKIPPED.")
        return

    n_prompt = ex["prompt_len"]
    n_total = len(ex["input_ids"])
    n_answer = n_total - n_prompt
    print("\n" + "=" * 70)
    print("Token counts")
    print("=" * 70)
    print(f"prompt tokens : {n_prompt}")
    print(f"answer tokens : {n_answer}")
    print(f"total tokens  : {n_total}  (max_seq_len={config['max_seq_len']})")
    print(f"truncated     : {ex['truncated']}")

    print("\n" + "=" * 70)
    print("Label masking  (-100 = not trained on; the loss ignores these)")
    print("=" * 70)
    labels = ex["input_ids"].copy()  # not used; show from ex
    print(f"first {n_prompt} labels are -100 (the prompt)")
    print(f"remaining {n_answer} labels are the answer token ids")
    assert all(l == -100 for l in ex["labels"][:n_prompt]), "prompt not fully masked!"
    assert all(l != -100 for l in ex["labels"][n_prompt:]), "answer wrongly masked!"
    print("OK: prompt fully masked, answer fully unmasked.")

    print("\n" + "=" * 70)
    print("First 8 answer tokens, decoded one by one")
    print("=" * 70)
    for t in range(n_prompt, min(n_prompt + 8, n_total)):
        print(f"  pos {t:4d}  id {ex['input_ids'][t]:7d}  ->  {tok.decode([ex['input_ids'][t]])!r}")

    print("\n" + "=" * 70)
    print("Decoded answer span")
    print("=" * 70)
    print(repr(tok.decode(ex["input_ids"][n_prompt:])))
    print("\n(Should read as the worked solution, ending with the '#### <number>' "
          "line and then the end-of-turn token.)")

    # ---- lengths across the whole dataset: sanity for max_seq_len and cache size ----
    print("\n" + "=" * 70)
    print("Length stats across the dataset (informs max_seq_len and cache size)")
    print("=" * 70)
    lens, skipped, truncated = [], 0, 0
    for r in rows:
        e = tokenize_example(tok, r["question"], r["answer"], config["max_seq_len"])
        if e is None:
            skipped += 1
            continue
        lens.append(len(e["input_ids"]))
        truncated += e["truncated"]
    lens.sort()
    n = len(lens)
    def pct(q): return lens[min(n - 1, int(q * n))]
    print(f"kept {n} / {len(rows)} examples  (skipped {skipped}: prompt too long)")
    print(f"truncated to max_seq_len: {truncated}")
    print(f"token length: min {lens[0]}, p50 {pct(0.5)}, p90 {pct(0.9)}, "
          f"p99 {pct(0.99)}, max {lens[-1]}")
    approx_gb = sum(lens) * (50 * 2 + 50 * 4 + 4 + 4 + 2) / 1e9
    print(f"approx cache size at top_k=50: ~{approx_gb:.2f} GB")
    if truncated > 0.02 * n:
        print(f"[!] {100*truncated/n:.1f}% truncated -- consider raising max_seq_len.")

    if args.check_fake:
        print("\n" + "=" * 70)
        print("Dataloader wiring test (fake data path, CPU)")
        print("=" * 70)
        from src.data import build_dataloader
        cfg = dict(config, use_fake_data=True)
        dl = build_dataloader(cfg, tok)
        batch = next(iter(dl))
        for k, v in batch.items():
            print(f"  {k:24s} {tuple(v.shape)}  {v.dtype}")
        print("OK: batch assembled. (Values are random here; this only tests plumbing.)")


if __name__ == "__main__":
    main()