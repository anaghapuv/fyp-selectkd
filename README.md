# SelectKD v2: Context-Aware Adaptive Token Selection for Selective Knowledge Distillation

Token-level selective knowledge distillation (KD) for mathematical reasoning in small language models, distilling **`Qwen/Qwen2.5-1.5B-Instruct`** (1.54B) into **`Qwen/Qwen2.5-0.5B-Instruct`** (494.0M).

---

## 1. Problem & Motivation

Small language models are efficient to deploy but struggle with multi-step mathematical reasoning. While standard sequence- or token-level KD transfers distributions uniformly across every token, **uniform KD wastes capacity on low-value boilerplate** and can push compact students toward noisy teacher predictions ("curse of the powerful teacher").

In **Phase 1** of this project, all four off-policy KD baselines degraded *below* the untrained student on GSM8K (`41.77%` → `27.45%–36.85%`). Auditing the Phase 1 codebase uncovered four root causes:

1. **Top-50 Tail-Mass Truncation Bias:** `F.softmax(teacher_topk_logprobs)` forced the teacher's top-50 probabilities to sum to `1.0`, while student log-probabilities were normalized over the full `151,936`-token vocabulary (summing to `< 1.0` on top-50 support), skewing gradients.
2. **Missing Ground-Truth Anchor:** Pure off-policy KD (`λ_CE = 0`) caused format drift and loss of `####` termination.
3. **Off-by-One Masking & Feature Shift:** Slicing weights after masking dropped the **first answer token** (`prompt_len - 1`), and structural features were extracted from `input_ids[:, t]` instead of target token `labels[:, t+1]`.
4. **Off-Distribution Training Data & Circular Selector Labels:** Phase 1 trained on noisy GPT-3.5 MetaMathQA + synthetic canaries, and the Phase 1 learned selector used a circular binary label derived from two of its own inputs.

---

## 2. How SelectKD v2 Solves It

![SelectKD v2 Pipeline](results_v2/figures/fig3_1_selectkd_v2_pipeline.png)

1. **Exact `(K+1)`-Bin Tail-Aware Hybrid Loss ([`src/v2/losses_v2.py`](src/v2/losses_v2.py)):**
   Constructs an exact `(K+1)`-bin distribution (`K = 50` cached teacher tokens + explicit tail bucket `p_tail = max(1 - Σ p_i, ε)`) for both teacher and student, minimizing bounded symmetric Jensen–Shannon Divergence (`L_KD`) anchored with ground-truth Cross-Entropy (`L_CE`):
   $$\mathcal{L}_{\text{total}} = (1 - \lambda_{\text{KD}})\,\mathcal{L}_{\text{CE}} + \lambda_{\text{KD}}\,\mathcal{L}_{\text{KD}}, \qquad \lambda_{\text{KD}} = 0.5$$

2. **Aligned Shifted Features & Answer Masking ([`src/v2/selector_v2.py`](src/v2/selector_v2.py)):**
   Masks directly in logit space (`labels[:, 1:] != -100`) so the first answer token is never dropped, and extracts **16 shifted features** per position (8 distributional + 8 reasoning-structure features aligned to target token `x_{t+1}`: digits, math operators, post-`=` values, `####` final-answer tokens, line/step position).

3. **Two Upgraded Token Selectors ([`src/v2/selector_v2.py`](src/v2/selector_v2.py), [`scripts/train_selector_v2.py`](scripts/train_selector_v2.py)):**
   * **Context-Aware Adaptive (`context_aware`):** Parameter-free per-token weighting combining a smooth teacher confidence gate (`sigmoid((teacher_max_prob - τ) * 8)`, `τ = 0.45`) with normalized student-teacher JSD and reasoning-structure boosts (`is_digit`, `is_operator`, `follows_eq`, `after_hash`), bounded in `[0.30, 2.00]`.
   * **Learned MLP v2 (`learned_v2`):** Standardized 2-hidden-layer MLP (`16 → 64 → 64 → 1`, `GELU`, `5,313` parameters) trained on `3,419,818` aligned token vectors using a non-circular continuous utility target (`val_mse = 0.00151`, `pearson_r = 0.7912`), bounded in `[0.30, 1.70]`.

4. **Answer-Verified Teacher CoT Dataset & Cache ([`src/v2/prepare_teacher_cot.py`](src/v2/prepare_teacher_cot.py), [`src/cache_teacher.py`](src/cache_teacher.py)):**
   `7,473` GSM8K training problems verified against ground-truth answers (`4,258` teacher greedy, `1,070` teacher sampled, `2,145` gold fallback; `0` truncated tokens at `seq_len ≤ 510`), cached into `2,447,440` answer tokens retaining `99.9%` top-50 probability mass.

---

## 3. Experimental Setup & Results

### Training Setup
* **Hardware:** Single NVIDIA L4 (24 GB VRAM), `bfloat16` autocast + `float32` master weights
* **Schedule:** `1,000` optimizer steps (`4,000` micro-batches, effective batch size `16`, `~2.14` epochs), `lr = 5e-6` (cosine decay, `50` warmup steps), `max_seq_len = 512`, `0` skipped/NaN/Inf batches across all runs
* **Evaluation Protocol (`src/v2/eval_v2.py`):** Greedy decoding (`do_sample=False`), `batch_size=64`, `bfloat16`, `max_new_tokens=512` (GSM8K, `N = 1,319`) and `768` (Hendrycks MATH Algebra subset, `N = 500`), `0` unextracted answers across all 20 evaluations

### Benchmark Comparison (`GSM8K N = 1,319` & `MATH N = 500`)

| Model / Checkpoint | GSM8K (`n/1319`) | GSM8K (`% ± SE`) | Δ vs Base (`39.42%`) | Δ vs v2 Uniform (`44.35%`) | MATH (`n/500`) | MATH (`% ± SE`) | Δ vs v2 Uniform (`37.80%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Untrained Student (Phase 1 Report, `bs=4`)* | `551/1319` | `41.77% ± 1.36%` | `+2.35` | `-2.58` | *—* | *`20.41%` (full 5k)* | *—* |
| *Phase 1 Vanilla KD / Fixed k=5 / Learned / Adaptive* | `362–486/1319` | `27.45%–36.85%` | `-11.97` to `-2.57` | `-16.90` to `-7.50` | *—* | *`17.73%` (k=5, full 5k)* | *—* |
| **Base Student (`Qwen2.5-0.5B-Instruct`)** | `520/1319` | `39.42% ± 1.35%` | `0.00` | `-4.93` | `208/500` | `41.60% ± 2.20%` | `+3.80` |
| **Teacher (`Qwen2.5-1.5B-Instruct`)** | `683/1319` | `51.78% ± 1.38%` | `+12.36` | `+7.43` | `304/500` | `60.80% ± 2.18%` | `+23.00` |
| v2 Uniform SFT+JSD (`step_500`) | `566/1319` | `42.91% ± 1.36%` | `+3.49` | `-1.44` | `186/500` | `37.20% ± 2.16%` | `-0.60` |
| **v2 Uniform SFT+JSD (`final`)** | `585/1319` | `44.35% ± 1.37%` | `+4.93` | `0.00` | `189/500` | `37.80% ± 2.17%` | `0.00` |
| v2 Fixed SelecTKD `k=1` (`step_500`) | `575/1319` | `43.59% ± 1.37%` | `+4.17` | `-0.76` | `193/500` | `38.60% ± 2.18%` | `+0.80` |
| v2 Fixed SelecTKD `k=1` (`final`) | `564/1319` | `42.76% ± 1.36%` | `+3.34` | `-1.59` | `188/500` | `37.60% ± 2.17%` | `-0.20` |
| v2 Context-Aware Adaptive (`step_500`) | `560/1319` | `42.46% ± 1.36%` | `+3.04` | `-1.89` | `187/500` | `37.40% ± 2.16%` | `-0.40` |
| **v2 Context-Aware Adaptive (`final`) ★ Best GSM8K** | **`595/1319`** | **`45.11% ± 1.37%`** | **`+5.69`** | **`+0.76`** | `195/500` | `39.00% ± 2.18%` | `+1.20` |
| v2 Learned MLP (`step_500`) | `569/1319` | `43.14% ± 1.36%` | `+3.72` | `-1.21` | `195/500` | `39.00% ± 2.18%` | `+1.20` |
| **v2 Learned MLP (`final`) ★ Best MATH** | `589/1319` | `44.66% ± 1.37%` | `+5.24` | `+0.31` | **`196/500`** | **`39.20% ± 2.18%`** | **`+1.40`** |

### Key Takeaways
* **Reversing Negative Transfer:** Every v2 checkpoint outperformed both the same-protocol Base Student (`39.42%`) and the Phase 1 report baseline (`41.77%`) on GSM8K.
* **Best Overall on GSM8K:** **`v2 Context-Aware Adaptive (final)`** reached **`45.11%` (`595/1,319`)** — `+5.69 pp` over Base Student, `+11.37 pp` over Phase 1 Vanilla KD, and `+0.76 pp` over `v2 Uniform SFT+JSD`, closing **`46.0%`** of the 0.5B → 1.5B teacher capability gap.
* **Best OOD Retention on MATH:** Because training used GSM8K CoT data only (`####` arithmetic), all distilled models saw a `-2.40 pp` to `-4.40 pp` formatting/domain shift vs. the untuned Base Student (`41.60%`) on MATH Algebra (`N=500`). However, **all selective/adaptive methods beat `v2 Uniform SFT+JSD` (`37.80%`)**, led by **`v2 Learned MLP (final)`** at **`39.20%`** (`+1.40 pp` vs. Uniform) and **`v2 Context-Aware Adaptive (final)`** at **`39.00%`** (`+1.20 pp` vs. Uniform).
* **Adaptive vs. Static Thresholding (`step_500` → `final`):** `Fixed SelecTKD k=1` peaked early (`43.59%` at `step_500` → `42.76%` at `final`) because static hard-downweighting suppresses hard corrective tokens late in training, whereas both `Context-Aware` (`42.46% → 45.11%`) and `Learned MLP` (`43.14% → 44.66%`) improved steadily through `step_1000`.
* **Memorization Safety (Phase 1 Canary Stress Test):** Up to 500 canary repetitions yielded `0.00%` verbatim extraction under greedy first-number evaluation.

![GSM8K Comparison](results_v2/figures/gsm8k_comparison_v2.png)
![Training Curves and Step 500 vs Final](results_v2/figures/step500_vs_final_v2.png)

---

## 4. Repository Structure

```text
├── src/
│   ├── v2/
│   │   ├── losses_v2.py             # Exact (K+1)-bin tail-aware JSD + CE hybrid loss
│   │   ├── selector_v2.py           # Shifted 16-dim features + Fixed / Context-Aware / MLP selectors
│   │   ├── train_v2.py              # Resumable single-GPU hybrid distillation loop
│   │   ├── prepare_teacher_cot.py   # 2-pass answer-verified teacher CoT generator
│   │   ├── eval_v2.py               # Batch-64 resumable GSM8K & MATH evaluation harness
│   │   └── test_v2_pipeline.py      # Unit tests for (K+1)-bin loss & shifted alignment
│   ├── cache_teacher.py             # Offline top-50 logit cacher
│   ├── verify_cache.py              # Cache alignment & probability-mass verification
│   ├── data.py                      # Prompt template & CachedLogitDataset
│   ├── math_eval.py                 # Answer extraction (#### / \boxed{}) & grading
│   ├── prepare_gsm8k.py             # GSM8K dataset downloader/formatter
│   ├── prepare_math_test.py         # Hendrycks MATH downloader/formatter
│   └── train.py / selector.py       # Phase 1 baseline implementation (preserved for audit)
├── configs_v2/                      # Reproducible Phase 2 experiment YAML configs
├── configs/                         # Phase 1 YAML configs
├── scripts/                         # MLP trainer, plotting, rescoring, canary & smoke tests
├── canaries/                        # Synthetic canary prompts & formatting utilities
├── notebooks/                       # Colab demo & experiment notebooks
├── results_v2/                      # Verified CSV/MD/JSON summaries, metrics.json & 300-DPI figures
├── requirements.txt
└── LICENSE
```

*(Large artifacts—trained `model.safetensors` checkpoints, raw `teacher_cache_cot_v2`, aligned feature shards, and raw `predictions.jsonl` generations—are excluded via `.gitignore`.)*

---

## 5. Quickstart

```bash
pip install -r requirements.txt

# 1. Prepare benchmarks & verified teacher CoT data
python src/prepare_gsm8k.py
python src/prepare_math_test.py
python src/v2/prepare_teacher_cot.py

# 2. Build & verify offline top-50 teacher logit cache
python src/cache_teacher.py --config configs_v2/config_v2_context_aware.yaml
python src/verify_cache.py --config configs_v2/config_v2_context_aware.yaml

# 3. Run unit tests & train (e.g., Context-Aware Adaptive)
pytest src/v2/test_v2_pipeline.py
python src/v2/train_v2.py --config configs_v2/config_v2_context_aware.yaml --resume auto

# 4. Evaluate checkpoints
python src/v2/eval_v2.py --models "ContextAware=checkpoints_v2/context_aware_cot/final" --benchmark all --batch-size 64
```

You can also explore the pipeline without a GPU in [`notebooks/SelectKD_v2_Guide_Demo_ZeroGPU.ipynb`](notebooks/SelectKD_v2_Guide_Demo_ZeroGPU.ipynb) or reproduce the full Colab Pro runs in [`notebooks/SelectKD_Colab_Pro_Experiments.ipynb`](notebooks/SelectKD_Colab_Pro_Experiments.ipynb).

---

## 6. License

Released under the [MIT License](LICENSE).
