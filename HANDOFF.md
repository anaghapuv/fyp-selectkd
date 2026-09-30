# HANDOFF — Vanilla KD baseline (Iteration 0)

_Last updated: 2026-09-29 · owner: S (Shreya) · code at e482ecd + uncommitted config fixes (section 5)_

## 1. Status at a glance

The vanilla knowledge-distillation baseline runs end to end on the RTX 4070 SUPER.
Data prep, teacher caching, cache verification, and training all work and have
been exercised on the real GPU.

| Stage                | State                | Evidence                                                  |
| -------------------- | -------------------- | --------------------------------------------------------- |
| GPU / model load     | working              | smoke_test passes; student 494M, teacher 1.54B            |
| GSM8K prep           | working              | 7473 train / 1319 test rows                               |
| Teacher top-50 cache | **built & verified** | 1.53M tokens; top-1==next 82.6%; mass 0.998; 0 problems   |
| Training loop        | working              | 20- and 200-step runs; loss 0.26 → 0.14; peak mem 10.0 GB |
| Configs              | tuned for 12 GB      | batch 1 × accum 16; per-config output dirs                |
| Eval harness (N)     | **not started**      | —                                                         |

## 2. Pipeline (run in this order)

```
prepare_gsm8k.py  ->  cache_teacher.py  ->  verify_cache.py  ->  train.py
   (data/*.jsonl)      (data/teacher_cache/)    (sanity gate)      (checkpoints/)
```

Environment: **Python 3.12** (3.14 has no torch wheel), CUDA 12.1 torch build,
`pip install -r requirements.txt setuptools`. `setuptools` is only there so
wandb 0.17.8 can import distutils on 3.12.

## 3. What each file does

**Pipeline (owner S)**

- `src/prepare_gsm8k.py` — downloads GSM8K, writes `{id,question,answer,final_answer}`
  JSONL. Strips `<<...>>` calculator annotations by default. `--split test` for N.
- `src/data.py` — **the locked interface.** Three things live here so every script
  agrees: (1) `PROMPT_TEMPLATE` + `tokenize_example` (the prompt format — **N must
  use the same one for eval**); (2) `CachedLogitDataset` reading the memmapped cache;
  (3) `build_dataloader(config, tokenizer)` that train.py calls. Read the ALIGNMENT
  CONTRACT comment at the top before touching the loss.
- `src/cache_teacher.py` — runs the teacher once over the train set, caches top-50
  log-probs + full-distribution entropy to flat `.npy` files. Resumable; safe to
  re-run after a disconnect. `--limit N` for a trial, `--overwrite` to rebuild.
- `src/verify_cache.py` — the gate before training. Checks shapes, NaN/Inf, sorted
  log-probs, and alignment (teacher top-1 == real next token, expect 60–90%).
  Exits non-zero on failure. **Run this after every cache rebuild.**
- `src/inspect_format.py` — CPU-only, no GPU/cache needed. Shows exactly what the
  model sees (prompt masking, token counts, length percentiles). `--check-fake`
  tests dataloader wiring.

**Training (owner A)**

- `src/train.py` — vanilla token-level KD. Forward-KL / reverse-KL / hard-CE over
  the teacher's top-50. fp32 master weights + bf16 autocast + gradient checkpointing
  to fit 12 GB. See section 4 for the step-counting convention.
- `scripts/smoke_test.py` — loads both models on GPU, one forward pass each, exercises
  all three loss types. First thing to run on a new machine.

**Config** — `config.yaml` is the real run (max_steps 2000). `config_20` / `config_200`
are shrunk copies for smoke/sanity runs.

## 4. Fixes made this round (train.py) — **A please read**

The training loop had several bugs; all are fixed in commit e482ecd:

1. **KD mask was off by one.** Loss now trains position t only when `labels[t+1]`
   is an answer token, per the alignment contract. Before, the first answer token
   was never distilled and the post-EOS position was.
2. **Step counting.** `max_steps` / `log_every` / `save_every` / `warmup_steps` now
   count **optimizer steps**, not micro-batches. Before, logging and intermediate
   checkpoints never fired (the accumulation boundary was always on an odd step).
   ⚠️ **A 2000-step run is now ~4.3 epochs of GSM8K (~50 min), 8× the old run.**
3. **LR schedule** uses `warmup_steps` + `lr_scheduler` via `get_scheduler`; before,
   the cosine reached only ~12% of its period and warmup was ignored.
4. **Precision.** fp32 master weights + bf16 autocast by default. Pure bf16 weights
   silently dropped AdamW updates at LR 1e-5. `fp32_master_weights: false` reverts.
5. **NaN handling.** A NaN loss drops only that micro-batch (keeps accumulated grads);
   a NaN grad-norm skips the update instead of corrupting weights.
6. **Logging** averages loss over batches actually seen; tok/s counts real tokens;
   peak GPU mem is logged.

## 5. Config settings (fixed this round)

`batch_size: 2` does not fit in 12 GB. All four configs now use **`batch_size: 1`,
`grad_accum_steps: 16`** — the same effective batch of 16, peak 10.0 GB. Each config
also got its own `output_dir` and W&B run name, so a sanity run no longer overwrites
a real one, and warmup is now proportionate to run length.

| Config        | Steps | Warmup | Epochs | Checkpoints | Output dir                    |
| ------------- | ----- | ------ | ------ | ----------- | ----------------------------- |
| `config_20`   | 20    | 2      | 0.04   | 1 + final   | `checkpoints/test_20`         |
| `config_200`  | 200   | 10     | 0.43   | 1 + final   | `checkpoints/test_200`        |
| `config`      | 2000  | 100    | 4.28   | 7 + final   | `checkpoints/vanilla_kd`      |
| `config_2000` | 2000  | 100    | 4.28   | 9 + final   | `checkpoints/vanilla_kd_2000` |

`config.yaml` is the canonical baseline run. `config_2000.yaml` is a near-duplicate
that differs only in logging/checkpoint frequency — consider deleting one of the two.
DELETED CONFIG2000

Effective batch (16) and `max_seq_len` (512) are unchanged, so these runs remain
comparable to the 20- and 200-step runs already done.

## 6. Measured numbers (PC, RTX 4070 SUPER)

- Cache: 1,531,409 tokens, top-1==next **82.6%**, next-in-top50 **99.8%**,
  mass captured **0.998** (min 0.835), 0 problem samples.
- Train (config_20, batch1/accum16): peak mem **10.0 GB**, **~2100 tok/s**,
  ~1.5 s/opt-step, loss 0.256 → 0.139. → full 2000-step run ≈ **50 min**.
- Checkpoints are fp32, ~2 GB each; config.yaml saves 7 + final ≈ **16 GB disk**.

## 7. Next steps

- **S:** configs are fixed (section 5) — push them so the PC picks them up.
- **A:** run the full baseline — `wandb login` then `python src/train.py --config
config.yaml` (or `--no-wandb`). Confirm loss curve + LR schedule in W&B. Hand the
  `checkpoints/vanilla_kd/final` path to N/C.
- **N:** build the eval harness on `data/gsm8k_test.jsonl`. **Import the prompt from
  `src/data.py` (`build_messages` / `PROMPT_TEMPLATE`)** — do not re-write it, or
  train/eval prompts will drift. Parse the final answer from the `#### <number>` line.
- **C:** record the baseline number in the results sheet once N reports it.
- **Later (S):** the entropy field is already cached per token — that is the hook for
  the context-aware token selector (the actual FYP contribution).

## 8. Gotchas

- `torch.cpu.amp.autocast` FutureWarning during training is harmless.
- Teacher and student must share a tokenizer (both Qwen2.5) — cache_teacher asserts this.
- The cache is keyed to teacher/prompt/seq-len; change any of those and
  verify_cache will refuse it. Rebuild with `--overwrite`.
- **Mac vs PC have diverged**: the PC still has the old local `sed` edits. The configs
  in git are now correct, so `git pull` on the PC and discard local config changes.
- Existing PC checkpoints live in `checkpoints/vanilla_kd` from test runs; the new
  configs write elsewhere, so clear that dir before the real run.

30 Sept Wednesday

METAMATH DATA LOADED

[S] Loaded 395000 MetaMathQA rows. Columns: ['type', 'query', 'original_question', 'response']

[S] Wrote 30000 rows to data/metamath_30k.jsonl   (dropped: {'wrong_type': 0, 'no_marker': 13, 'too_long': 1983})

[S] By type: {'MATH_SV': 912, 'GSM_Rephrased': 6510, 'MATH_Rephrased': 3868, 'GSM_FOBAR': 3152, 'GSM_AnsAug': 6398, 'MATH_AnsAug': 5750, 'MATH_FOBAR': 664, 'GSM_SV': 2746}
