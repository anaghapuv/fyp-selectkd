"""
verify_cache.py -- Sanity-check the teacher cache before handing it to A (owner: S).

    python src/verify_cache.py --config config.yaml

Checks: shapes, NaN/Inf, sorted log-probs, and -- most importantly -- ALIGNMENT.
On answer tokens, the teacher's top-1 at position t should usually equal the
real token at t+1. If "top-1 == next token" is high (~60-90% for a 1.5B model
on GSM8K) the alignment is right; if it's near 0% something is shifted.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import CachedLogitDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--num-samples", type=int, default=500, help="Samples to scan for stats.")
    args = p.parse_args()
    config = yaml.safe_load(open(args.config))

    ds = CachedLogitDataset(config["cache_dir"])
    tok = AutoTokenizer.from_pretrained(config["student_model"], trust_remote_code=True)
    m = ds.meta
    print(f"[S] Cache: {len(ds)} samples, {m['num_tokens']:,} tokens, top_k={m['top_k']}, "
          f"teacher={m['teacher_model']}")

    rng = np.random.default_rng(0)
    idxs = rng.choice(len(ds), size=min(args.num_samples, len(ds)), replace=False)

    top1_hit = in_topk = n_pred = 0
    mass, ents, gold_rank = [], [], []
    problems = 0
    for i in idxs:
        s = ds[int(i)]
        lp, ix, labels, ids = (s["teacher_topk_logprobs"], s["teacher_topk_indices"],
                               s["labels"], s["input_ids"])
        if not np.isfinite(lp.numpy()).all() or not np.isfinite(s["teacher_entropy"].numpy()).all():
            problems += 1
        if (lp > 1e-3).any() or (lp[:, :-1] < lp[:, 1:] - 1e-2).any():
            problems += 1  # log-probs must be <= 0 and sorted descending

        # Positions whose NEXT token is an answer token (the KD positions).
        pos = (labels[1:] != -100).nonzero().squeeze(-1)
        nxt = ids[pos + 1]
        top1_hit += (ix[pos, 0] == nxt).sum().item()
        hit = (ix[pos] == nxt[:, None])
        in_topk += hit.any(-1).sum().item()
        gold_rank += hit.float().argmax(-1)[hit.any(-1)].tolist()
        n_pred += len(pos)
        mass += lp[pos].exp().sum(-1).tolist()
        ents += s["teacher_entropy"][pos].tolist()

    print(f"\n[S] Over {len(idxs)} samples / {n_pred:,} answer positions:")
    print(f"    teacher top-1 == next token : {100 * top1_hit / n_pred:5.1f}%   (alignment check)")
    print(f"    next token within top-{m['top_k']}   : {100 * in_topk / n_pred:5.1f}%")
    print(f"    prob mass captured by top-{m['top_k']}: mean {np.mean(mass):.3f}, min {np.min(mass):.3f}")
    print(f"    teacher entropy (nats)      : mean {np.mean(ents):.3f}, "
          f"p50 {np.median(ents):.3f}, p90 {np.percentile(ents, 90):.3f}")
    print(f"    samples with problems       : {problems}")

    # Human-readable spot check of one sample.
    s = ds[int(idxs[0])]
    labels, ids = s["labels"], s["input_ids"]
    prompt_len = int((labels == -100).sum())
    print(f"\n[S] Sample {int(idxs[0])} -- prompt ({prompt_len} tokens):")
    print(tok.decode(ids[:prompt_len]))
    print("----- answer -----")
    print(tok.decode(ids[prompt_len:]))
    print("\n[S] Teacher predictions at the first answer positions:")
    for t in range(prompt_len - 1, min(prompt_len + 7, len(ids) - 1)):
        top3 = [tok.decode([int(k)]) for k in s["teacher_topk_indices"][t, :3]]
        probs = s["teacher_topk_logprobs"][t, :3].exp().tolist()
        pretty = ", ".join(f"{w!r} {p:.2f}" for w, p in zip(top3, probs))
        print(f"    pos {t:4d}  next={tok.decode([int(ids[t + 1])])!r:14}  teacher: {pretty}")

    ok = problems == 0 and top1_hit / n_pred > 0.3
    print("\n[S] CACHE LOOKS GOOD" if ok else "\n[S] CHECK FAILED -- look at the numbers above")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
