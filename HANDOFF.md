# HANDOFF — Vanilla KD baseline (Iteration 0)

_Last updated: 2026-09-30 · owner: S (Shreya)_

Items marked **[verify]** were planned or recommended but not confirmed on the PC at the time of writing. Check them before relying on them.

## 1. Status at a glance

| Stage                              | State                    | Notes                                                                 |
| ---------------------------------- | ------------------------ | --------------------------------------------------------------------- |
| GPU / model load                   | working                  | smoke_test passes; student 494M, teacher 1.54B                        |
| GSM8K prep                         | working                  | 7473 train / 1319 test                                                |
| MetaMathQA prep                    | working                  | 30,000 rows written to `data/metamath_30k.jsonl` (see section 4)      |
| GSM8K-only baseline                | **trained, no canaries** | side result; checkpoint folder rename pending on PC **[verify]**      |
| **Main baseline corpus**           | **decided: GSM8K + MetaMathQA mix** | `data/train_mix.jsonl`, expected 37,473 rows (+ canaries)  |
| Mix teacher cache                  | **not built yet**        | an accidental run must be deleted first; build only after canaries    |
| Canaries (C)                       | **waiting on Carol**     | must be in `train_mix.jsonl` BEFORE caching (section 5)               |
| Mix training run                   | not started              | blocked on cache                                                      |
| Eval harness (N)                   | **ready**                | eval.py, src/math_eval.py (answer extraction fix applied, all tests pass), scripts/rescore_predictions.py, prepare_math_test.py, run_benchmarks.py |

## 2. Pipeline (run in this order)

```
prepare_gsm8k.py ─┐
                  ├─> cat + canaries -> train_mix.jsonl -> cache_teacher.py -> verify_cache.py -> train.py
prepare_metamath.py ┘                    (data/)             (data/teacher_cache_mix/)  (gate)     (checkpoints/)
```

Environment: **Python 3.12**, CUDA 12.1 torch build, `pip install -r requirements.txt setuptools`.
PC uses a **conda env named `fyp`** (`conda activate fyp`). Mac uses a **venv** (`source .venv/bin/activate`). They do not need to match.
Run every script from the **repo root** (`from src.data import ...` needs it).

## 3. Files

**Pipeline (owner S)**

- `src/prepare_gsm8k.py` — GSM8K to `{id,question,answer,final_answer}` JSONL; strips `<<...>>` annotations. `--split test` for N.
- `src/prepare_metamath.py` — **new.** Converts MetaMathQA (`The answer is: X` becomes `\n#### X`), subsamples with a fixed seed, drops rows over `--max-tokens` (default 480) instead of truncating. `--n`, `--types GSM,MATH`, `--seed`.
- `src/data.py` — locked interface. `PROMPT_TEMPLATE`, `tokenize_example`, `CachedLogitDataset`, `build_dataloader`. Read the ALIGNMENT CONTRACT comment before touching the loss.
- `src/cache_teacher.py` — runs the teacher once, caches top-50 log-probs and full-distribution entropy. Resumable. `--limit N` for a trial. **Do not pass `--overwrite` unless you mean to destroy an existing cache.**
- `src/verify_cache.py` — sanity gate. Run after every cache build.
- `src/inspect_format.py` — CPU-only format check (prompt, masking, length stats).

**Training (owner A)**

- `src/train.py` — vanilla KD (forward-KL / reverse-KL / hard-CE over teacher top-50). fp32 master weights, bf16 autocast, gradient checkpointing. `max_steps`, `log_every`, `save_every`, `warmup_steps` count **optimizer steps**.
- `scripts/smoke_test.py` — first thing to run on a new machine.

**Evaluation & Benchmarking (owner N)**

- `eval.py` — unified evaluation harness for GSM8K and MATH. Uses locked `PROMPT_TEMPLATE` via tokenizer `apply_chat_template`, greedy decoding (`temperature=0.0`), logs outputs to `results/` and W&B.
- `src/math_eval.py` — math extraction and equivalence grading engine (`extract_answer`, `answers_equal`). Priority order: `####`, `\boxed{}`, conservative `"the final answer is"` declarations, last line fallback. Fixed against false intermediate equality captures (`=`), negative numbers preservation, LaTeX delimiter/units cleanup. (All self-tests passing).
- `scripts/rescore_predictions.py` — offline rescoring utility. Re-evaluates existing `predictions.jsonl` files and recomputes `metrics.json` without re-running expensive model generation.
- `src/prepare_math_test.py` — downloads and formats the Hendrycks MATH test split into `data/math_test.jsonl`.
- `scripts/run_benchmarks.py` — automated evaluation matrix runner across Base Student (`Qwen2.5-0.5B-Instruct`), Teacher (`Qwen2.5-1.5B-Instruct`), Vanilla KD (`checkpoints/vanilla_kd_mix/final`), and Selective KD checkpoints. Outputs markdown and CSV tables in `results/`.

## 4. Data

**MetaMathQA subset** (`python src/prepare_metamath.py --n 30000 --out data/metamath_30k.jsonl`, seed 42):

- Loaded 395,000 rows; wrote 30,000.
- Dropped: 13 with no `The answer is:` marker, 1,983 too long (about 6%), 0 wrong type.
- By type: GSM_Rephrased 6510, GSM_AnsAug 6398, GSM_FOBAR 3152, GSM_SV 2746, MATH_AnsAug 5750, MATH_Rephrased 3868, MATH_SV 912, MATH_FOBAR 664. That is about 63% GSM-style and 37% MATH-style.

**Why 30k:** one 2000-step run sees 2000 × 16 = 32,000 samples. Caching more rows than a run can read wastes teacher time and disk. Choose rows and steps together: rows ≈ steps × 16 for one epoch. A 100k rebuild with about 6,000 steps is the natural scaling experiment if time allows.

**Mix build:**

```bash
cat data/gsm8k_train.jsonl data/metamath_30k.jsonl [canaries.jsonl] > data/train_mix.jsonl
wc -l data/train_mix.jsonl      # 37473 + number of canary rows
```

Epoch math: 32,000 samples seen ÷ 37,473 rows is about 0.85 epochs. Each row is seen at most once, and roughly 15% are never seen. The old GSM8K-only run was about 4.3 epochs, so the two are not comparable.

## 5. Canaries (Carol)

- **Must be added before `cache_teacher.py`.** The cache records the sample and token counts, so adding rows afterwards forces a full rebuild.
- File needs the same four fields as other rows; each answer ends with a `#### <value>` line; each row fits in 512 tokens.
- **Canary Configuration (Finalized):** 
  - 200 unique canaries total.
  - Repetition tiers: 1x, 5x, 10x, and 25x.
  - Total canary rows: 2,050 (approx 5.1% of the 39,523 total mix dataset).
  - ID prefix: `canary-` (e.g., `canary-c0001-r001`).
  - File: `canaries_formatted.jsonl`.
- Vanilla and selective runs must train on the **identical** file. Once the canaries are in, treat the corpus as frozen.
- **An accidental cache run happened.** If it wrote `data/teacher_cache_mix/`, delete it (`rm -rf data/teacher_cache_mix`); it was built without canaries. **[verify]**

## 6. Filename schema

Corpus goes at the end of a name, method before it. The **cache is named for the corpus only** (the teacher's output does not depend on the student method), so vanilla and selective runs share it. Checkpoints carry `{method}_{corpus}`.

| Config                                       | Purpose                                   | train_file                | cache_dir                  | output_dir                       |
| -------------------------------------------- | ----------------------------------------- | ------------------------- | -------------------------- | -------------------------------- |
| `config.yaml`                                | **Main baseline**, 2000 steps             | `data/train_mix.jsonl`    | `data/teacher_cache_mix`   | `checkpoints/vanilla_kd_mix`     |
| `config_gsm8k.yaml`                          | GSM8K-only side result                    | `data/gsm8k_train.jsonl`  | `data/teacher_cache_gsm8k` | `checkpoints/vanilla_kd_gsm8k`   |
| `config_test_20.yaml`, `config_test_200.yaml`| Smoke and sanity runs on the mix          | `data/train_mix.jsonl`    | `data/teacher_cache_mix`   | `checkpoints/test_mix_20`, `_200`|

W&B run names use hyphens and match the folder names (`vanilla-kd-mix`, `vanilla-kd-gsm8k`, `test-mix-20`).
Inside every run folder: `final/` is the last weights (**evaluate this one**), `step_N/` are mid-run snapshots. Do not rename these.
Selective runs will follow the same pattern: `config_selective.yaml`, `checkpoints/selective_kd_mix`, reusing `teacher_cache_mix`.
`batch_size: 1`, `grad_accum_steps: 16` in every config (batch 2 does not fit in 12 GB).
After copying any config, check the four path lines: `grep -E "^(train_file|cache_dir|output_dir|wandb_run_name):" config*.yaml`. A forgotten `output_dir` silently overwrites the old run.

**Renames still to do on the PC [verify]:**

```bash
mv data/teacher_cache data/teacher_cache_gsm8k
mv checkpoints/vanilla_kd checkpoints/vanilla_kd_gsm8k
```

## 7. Measured numbers and estimates

Measured (GSM8K, PC, RTX 4070 SUPER):

- Cache: 1,531,409 tokens (about 205 per row), top-1==next 82.6%, in-top-50 99.8%, mass 0.998, entropy mean 0.500 / p50 0.154 / p90 1.535, 0 problem samples. Cache folder 454 MB.
- Training: peak mem about 10.0 GB, about 2100 tok/s, about 1.5 s per optimizer step, loss 0.26 to 0.14 over the short runs.

Estimates for the mix (not measured yet):

- Mix cache about 2.7 to 3 GB. Do not expect 82.6% top-1: MATH content and GPT-3.5-style solutions are harder to predict, and entropy should be higher. Anything comfortably above 50% still indicates correct alignment; near 0% means a shift bug.
- Caching time about 6x the GSM8K cache time (guess: 10 to 40 min).
- Training 2000 steps: about 1 to 1.5 h depending on average row length (52 min at 205 tokens per row, about 76 min at 300). Read `tok/s` in the first log lines, or run `config_test_20.yaml` first.
- `train.py` has no resume. An interrupted run restarts from zero, so keep one mid-run snapshot.

## 8. Next steps

- **S:** get canaries from Carol, build `train_mix.jsonl`, then `cache_teacher.py --config config.yaml`, `verify_cache.py`, `train.py --config config_test_20.yaml --no-wandb`. Then hand the cache to A.
- **A:** run `python src/train.py --config config.yaml`. Confirm the loss curve and LR schedule in W&B. Decide how to handle `reverse_kl` going negative (the student's probabilities over only the top-50 tokens do not sum to 1).
- **N:** ~~build the eval harness on `data/gsm8k_test.jsonl` and a MATH test set.~~ **[DONE: eval.py, src/math_eval.py, src/prepare_math_test.py, scripts/run_benchmarks.py ready]**
  1. Generate test splits:
     ```bash
     python src/prepare_gsm8k.py --split test --out data/gsm8k_test.jsonl
     python src/prepare_math_test.py --out data/math_test.jsonl
     ```
  2. Run zero-row baseline on untuned `Qwen/Qwen2.5-0.5B-Instruct`:
     ```bash
     python eval.py --model Qwen/Qwen2.5-0.5B-Instruct --benchmark both --no-wandb
     ```
  3. Once Anagha (A) shares `checkpoints/vanilla_kd_mix/final`, evaluate vanilla baseline and generate benchmark matrix:
     ```bash
     python scripts/run_benchmarks.py --models Qwen/Qwen2.5-0.5B-Instruct checkpoints/vanilla_kd_mix/final
     ```
- **C:** ~~send canaries with count, repetition, and id prefix (section 5).~~ **[DONE: see section 5]** Record the corpus settings in the results sheet: `--n 30000`, `--types GSM,MATH`, `--seed 42`, canary file name `canaries_formatted.jsonl` and row count 2,050.
- **Later (S):** the per-token entropy is already cached, which is the hook for the selective token selector.

## 9. Disk (PC /home was at 94% with 5.7 GB free)

- The 12 GB pip cache was the main user: `pip cache purge && conda clean -a -y` **[verify done]**.
- Mix run needs about 3 GB (cache) plus about 2 GB per fp32 checkpoint. Set `save_every: 1000` in `config.yaml` and `save_every: 100000` in the test configs so a run writes `step_1000` plus `final`, about 4 GB. **[verify applied]**
- Keep `~/.cache/huggingface/hub` (Qwen models, about 4 GB).
- Aim for at least 15 GB free before starting the mix run.

## 10. Gotchas

- `sed -i` needs an empty `''` argument on the Mac (`sed -i '' ...`); not on the PC.
- If `git pull` on the PC is blocked by old local `sed` edits, run `git checkout -- .` first (configs in git are the correct ones).
- Do not set `HF_HUB_OFFLINE=1` on a machine that has not yet downloaded the models; `unset` it before running `prepare_metamath.py` for the first time.
- `torch.cpu.amp.autocast` FutureWarning during training is harmless.
- The cache is keyed to teacher, prompt template, `max_seq_len`, and the sample count. If any change, `verify_cache`/`cache_teacher` refuses it; rebuild with `--overwrite`.
- `.gitignore` covers `data/`, `checkpoints/`, `wandb/`, `.venv/`. Only code and configs go to GitHub, so `data/` must be rebuilt on each machine.
