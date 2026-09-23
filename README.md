\# FYP: Context-Aware Adaptive Token Selection for Selective KD



\## Day 0 Decisions (Sept 18)



1\. GPU: Google Colab Pro (T4/A100), moving to VJTI DGX 172.18.33.4

2\. Model pair: Qwen2.5-0.5B-Instruct (student) + Qwen2.5-1.5B-Instruct (teacher)

3\. Config: seed=42, LR=1e-5, batch=4, grad\_accum=4, max\_steps=2000, seq\_len=512

4\. Shared results sheet: (link)

5\. W\&B project: fyp-selectkd



\## Interface contracts (LOCKED)



\### Data loader (src/data.py)

Returns dict per sample:

\- input\_ids: \[T] LongTensor

\- attention\_mask: \[T] LongTensor

\- labels: \[T] LongTensor (-100 on prompt)

\- teacher\_topk\_logprobs: \[T, 50] FloatTensor

\- teacher\_topk\_indices: \[T, 50] LongTensor



\## Roles

\- A (Anagha): Infra / train.py / checkpointing

\- S (Shreya): Data pipeline / teacher logit cache / selector

\- N (Niharika): Eval harness / GSM8K / MATH

\- C (Carol): Canaries / report / results sheet



\## Critical path

\- S -> A by Sept 23: teacher logit cache on disk

\- A -> N/C by Sept 25: trained checkpoint

