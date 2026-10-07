# FYP: Context-Aware Adaptive Token Selection for Selective KD

## Day 0 Decisions (Sept 18)

1. GPU: Google Colab Pro (T4/A100), moving to VJTI DGX 172.18.33.4
2. Model pair: Qwen2.5-0.5B-Instruct (student) + Qwen2.5-1.5B-Instruct (teacher)
3. Config: seed=42, LR=1e-5, batch=4, grad_accum=4, max_steps=2000, seq_len=512
4. Shared results sheet: (link)
5. W&B project: fyp-selectkd

## Interface contracts (LOCKED)

### Data loader (src/data.py)
Returns dict per sample:
- input_ids: [T] LongTensor
- attention_mask: [T] LongTensor
- labels: [T] LongTensor (-100 on prompt)
- teacher_topk_logprobs: [T, 50] FloatTensor
- teacher_topk_indices: [T, 50] LongTensor

### Evaluation Harness (eval.py, src/math_eval.py, scripts/rescore_predictions.py)
- Prompt formatting: Uses exact `PROMPT_TEMPLATE` from `src/data.py` via tokenizer `apply_chat_template`
- Generation: Greedy decoding (`temperature=0.0`, `max_new_tokens=512`, `do_sample=False`)
- Answer extraction & grading: `src/math_eval.py` (`####`, `\boxed{}`, conservative `"the final answer is"` extraction, negative number preservation, LaTeX normalization, float & algebraic equivalence)
- Rescoring utility: `scripts/rescore_predictions.py` to re-grade existing `predictions.jsonl` files without re-generating outputs
- Evaluation outputs: Saved to `results/{model}/{benchmark}/` with `predictions.jsonl` and `metrics.json`
- Matrix runner: `scripts/run_benchmarks.py` across Base Student, Teacher, and KD Checkpoints

## Roles
- A (Anagha): Infra / train.py / checkpointing
- S (Shreya): Data pipeline / teacher logit cache / selector
- N (Niharika): Eval harness / GSM8K / MATH / Benchmark Matrix
- C (Carol): Canaries / report / results sheet

## Critical path
- S -> A by Sept 23: teacher logit cache on disk
- A -> N/C by Sept 25: trained checkpoint
- N -> Team: Zero-row baselines & checkpoint evaluation matrix (GSM8K + MATH)
