"""
selector_v2.py -- Aligned, non-saturated token selection & context-aware importance weighting.

Fixes all four selector bugs identified in the audit:
1. Off-by-one masking bug:
   Weights are computed directly on the shifted [B, T-1] prediction positions
   matching `mask = (labels[:, 1:] != -100)`, so position `prompt_len - 1`
   (predicting the FIRST answer token) is NEVER silently dropped.
2. 1-token reasoning-feature shift bug:
   Reasoning-structure features at index t are extracted from the TARGET token
   `input_ids[:, t+1]` (and context up to `t`), matching the distributional
   features from `student_logits[:, t]` and `teacher_topk[:, t]`.
3. Full-vocab tail-aware student entropy:
   Includes the tail probability mass (1 - sum(q_topk)) instead of summing only
   over teacher top-50 tokens.
4. Non-saturated, anchor-safe selective weighting:
   Supports:
   - `fixed_v2`: fixed top-k rule (e.g. k=1 or k=5) with bounded floor w_min
   - `context_aware`: parameter-free context-aware selector combining teacher
     confidence gating, student-teacher divergence (JSD), and reasoning-structure
     importance boosts (digits, operators, post-'=', '####' final answer tokens)
   - `learned_v2`: standardized 2-layer MLP selector trained on non-circular
     distributional + reasoning value targets
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses_v2 import _topk_with_tail_distributions, kd_divergence_per_token

FEATURE_DIM = 16


def extract_shifted_features(
    student_logits: torch.Tensor,        # [B, T, V]
    teacher_topk_logprobs: torch.Tensor, # [B, T, K]
    teacher_topk_indices: torch.Tensor,  # [B, T, K]
    input_ids: torch.Tensor,             # [B, T]
    labels: torch.Tensor,                # [B, T]
    tokenizer=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 16 aligned features [B, T-1, 16] for predicting token t+1.

    Feature indices (0..7 distributional, 8..15 reasoning-structure of target t+1):
        0: student_entropy (full-vocab tail-aware)
        1: teacher_entropy (tail-aware from top-K + tail)
        2: teacher_max_prob
        3: argmax_agree (student argmax == teacher top-1)
        4: in_top5 (student argmax in teacher top-5)
        5: in_top50 (student argmax in teacher top-50)
        6: teacher_top1_student_logprob_norm (normalized in [-1, 0])
        7: per_token_jsd (bounded [0, ln 2] divergence)
        8: rel_pos (relative answer position in [0, 1])
        9: dist_newline_norm (distance from last newline before target)
       10: follows_eq (previous token ends with '=')
       11: in_num_expr (target is digit/operator or adjacent to '=')
       12: is_digit_tok (target token contains digits)
       13: is_operator (target token contains math operator + - * / = < >)
       14: after_hash (target token is at or after '####' marker)
       15: step_idx_norm (reasoning line index / 20.0, capped at 1.0)

    Returns:
        features: [B, T-1, 16] float32
        mask:     [B, T-1] bool (labels[:, 1:] != -100)
    """
    with torch.no_grad():
        logits_s = student_logits[:, :-1].float()
        t_lp_s = teacher_topk_logprobs[:, :-1]
        t_ix_s = teacher_topk_indices[:, :-1].to(logits_s.device)
        mask = (labels[:, 1:] != -100)

        B, T_s, V = logits_s.shape
        device = logits_s.device

        p_full, log_p_full, q_full, log_q_full, _ = _topk_with_tail_distributions(
            logits_s, t_lp_s, t_ix_s, temperature=1.0
        )

        # 0..7 Distributional features (predicting token t+1)
        student_entropy = -(q_full * log_q_full).sum(dim=-1)
        teacher_entropy = -(p_full * log_p_full).sum(dim=-1)
        teacher_max_prob = p_full[:, :, :-1].max(dim=-1).values

        student_argmax = logits_s.argmax(dim=-1, keepdim=True)
        teacher_argmax = t_ix_s[:, :, 0:1]
        argmax_agree = (student_argmax == teacher_argmax).float().squeeze(-1)
        in_top5 = (t_ix_s[:, :, :5] == student_argmax).any(dim=-1).float()
        in_top50 = (t_ix_s == student_argmax).any(dim=-1).float()

        norm_factor = math.log(V)
        teacher_top1_student_rank = (log_q_full[:, :, 0] / norm_factor).clamp(min=-1.0, max=0.0)
        per_token_jsd = kd_divergence_per_token(
            p_full, log_p_full, q_full, log_q_full, loss_type="jsd", jsd_beta=0.5
        )

        # 8..15 Reasoning-structure features aligned to TARGET token input_ids[:, t+1]
        rel_pos = torch.arange(T_s, device=device).float() / max(T_s - 1, 1)
        rel_pos = rel_pos.unsqueeze(0).expand(B, T_s)

        dist_newline = torch.zeros(B, T_s, device=device)
        follows_eq = torch.zeros(B, T_s, device=device)
        in_num_expr = torch.zeros(B, T_s, device=device)
        is_digit_tok = torch.zeros(B, T_s, device=device)
        is_operator = torch.zeros(B, T_s, device=device)
        after_hash = torch.zeros(B, T_s, device=device)
        step_idx = torch.zeros(B, T_s, device=device)

        if input_ids is not None and tokenizer is not None:
            operators = set("+-*/=<>")
            ids = input_ids.cpu().tolist()
            decode_cache: dict[int, str] = {}
            for seq in ids:
                for tok_id in seq:
                    if tok_id not in decode_cache:
                        try:
                            decode_cache[tok_id] = tokenizer.decode([tok_id], skip_special_tokens=True)
                        except Exception:
                            decode_cache[tok_id] = ""

            for b in range(B):
                last_newline = -1
                prev_tok_stripped = ""
                step_count = 0
                seen_hash = False
                # Position t predicts target token at index t + 1
                for t in range(T_s):
                    raw_target = decode_cache.get(ids[b][t + 1], "")
                    tok = raw_target.strip()
                    raw_ctx = decode_cache.get(ids[b][t], "")
                    ctx_stripped = raw_ctx.strip()

                    if "\n" in raw_ctx:
                        last_newline = t
                        step_count += 1

                    dist_newline[b, t] = float(t - last_newline) if last_newline >= 0 else float(t)
                    has_digit = any(c.isdigit() for c in tok)
                    has_op = any(c in operators for c in tok)
                    is_digit_tok[b, t] = 1.0 if has_digit else 0.0
                    is_operator[b, t] = 1.0 if has_op else 0.0

                    after_eq_flag = ctx_stripped.endswith("=") or prev_tok_stripped.endswith("=")
                    follows_eq[b, t] = 1.0 if after_eq_flag else 0.0
                    in_num_expr[b, t] = 1.0 if (has_digit or has_op or after_eq_flag) else 0.0

                    if "###" in raw_target or "###" in raw_ctx:
                        seen_hash = True
                    after_hash[b, t] = 1.0 if seen_hash else 0.0
                    step_idx[b, t] = float(step_count)
                    prev_tok_stripped = ctx_stripped

        dist_newline_norm = (dist_newline / max(T_s - 1, 1)).clamp(0.0, 1.0)
        step_idx_norm = (step_idx / 20.0).clamp(0.0, 1.0)

        features = torch.stack([
            student_entropy, teacher_entropy, teacher_max_prob,
            argmax_agree, in_top5, in_top50,
            teacher_top1_student_rank, per_token_jsd,
            rel_pos, dist_newline_norm, follows_eq, in_num_expr,
            is_digit_tok, is_operator, after_hash, step_idx_norm,
        ], dim=-1)

        return features, mask


def select_fixed_v2(
    student_logits: torch.Tensor,        # [B, T, V]
    teacher_topk_indices: torch.Tensor,  # [B, T, K]
    labels: torch.Tensor,                # [B, T]
    k: int = 1,
    beta: float = 0.25,
) -> tuple[torch.Tensor, float]:
    """Corrected fixed-rule SelecTKD on shifted [B, T-1] prediction positions.

    Fixes:
    - Uses shifted mask (labels[:, 1:] != -100) so the first answer token is kept.
    - Defaults to k=1 (teacher argmax agreement, ~75-85% TAR instead of 99.7%
      saturation at k=5) and non-starvation floor beta=0.25.
    """
    logits_s = student_logits[:, :-1]
    t_ix_s = teacher_topk_indices[:, :-1].to(logits_s.device)
    mask = (labels[:, 1:] != -100)

    k = min(k, t_ix_s.shape[-1])
    student_argmax = logits_s.argmax(dim=-1, keepdim=True)
    in_topk = (t_ix_s[:, :, :k] == student_argmax).any(dim=-1)

    weights = beta + (1.0 - beta) * in_topk.float()
    weights = weights * mask.float()

    denom = mask.float().sum().clamp(min=1.0)
    tar = ((in_topk & mask).float().sum() / denom).item()
    return weights, tar


def select_context_aware(
    features: torch.Tensor,              # [B, T-1, 16]
    mask: torch.Tensor,                  # [B, T-1] bool
    teacher_conf_tau: float = 0.45,
    jsd_boost: float = 1.0,
    reasoning_boost: float = 0.75,
    answer_boost: float = 0.75,
    w_min: float = 0.30,
    w_max: float = 2.00,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Context-aware adaptive per-token weighting from distributional + reasoning features.

    Design principles:
    1. Teacher confidence gate (curse-of-powerful-teacher protection):
       Tokens where the teacher itself is uncertain (low teacher_max_prob) are
       smoothly down-weighted toward w_min instead of forcing noisy teacher guesses.
    2. Distributional learning value:
       Among confident teacher positions, tokens with higher student-teacher
       JSD (where the student hasn't yet matched the teacher) receive up-weighting.
    3. Reasoning-structure boost:
       Mathematically critical tokens (digits, operators, post-'=' values, and
       '####' final answer tokens) receive explicit structural importance boosts.
    4. Anchor-safe bounds:
       Clipped to [w_min, w_max] (and normalized in losses_v2) so easy prose
       tokens still retain >= w_min distillation + full ground-truth SFT anchor.
    """
    teacher_max_prob = features[:, :, 2]
    per_token_jsd = features[:, :, 7]
    follows_eq = features[:, :, 10]
    is_digit = features[:, :, 12]
    is_operator = features[:, :, 13]
    after_hash = features[:, :, 14]

    # Smooth teacher confidence gate in [0, 1] centered at teacher_conf_tau
    conf_gate = torch.sigmoid((teacher_max_prob - teacher_conf_tau) * 8.0)

    # Normalized divergence signal in [0, 1] (JSD is in [0, ln 2 ~= 0.693])
    jsd_norm = (per_token_jsd / 0.35).clamp(0.0, 1.0)

    # Reasoning-criticality indicators of the target token t+1
    is_math_tok = ((is_digit > 0.5) | (is_operator > 0.5) | (follows_eq > 0.5)).float()

    raw_weight = (
        w_min
        + (1.0 - w_min) * conf_gate
        + jsd_boost * conf_gate * jsd_norm
        + reasoning_boost * conf_gate * is_math_tok
        + answer_boost * after_hash
    )
    weights = raw_weight.clamp(min=w_min, max=w_max) * mask.float()

    mask_f = mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    # Track "effective high-focus rate" (tokens boosted above 1.0) and reasoning share
    focus_rate = (((weights > 1.0) & mask).float().sum() / denom).item()
    mean_w = (weights.sum() / denom).item()
    return weights, {"tar": focus_rate, "mean_weight": mean_w}


class StandardizedTokenImportanceMLP(nn.Module):
    """2-layer MLP with stored feature mean/std buffers for standardized inference."""

    def __init__(self, n_features: int = FEATURE_DIM, hidden: int = 64):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(n_features))
        self.register_buffer("feat_std", torch.ones(n_features))
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp(min=1e-5))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = (features - self.feat_mean) / self.feat_std.clamp(min=1e-5)
        return torch.sigmoid(self.net(x)).squeeze(-1)


def select_learned_v2(
    mlp: StandardizedTokenImportanceMLP,
    features: torch.Tensor,              # [B, T-1, 16]
    mask: torch.Tensor,                  # [B, T-1] bool
    w_min: float = 0.30,
    w_max: float = 1.70,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Anchor-safe continuous weighting from the upgraded StandardizedTokenImportanceMLP."""
    with torch.no_grad():
        score = mlp(features)  # [B, T-1] in [0, 1]
    weights = (w_min + (w_max - w_min) * score) * mask.float()
    denom = mask.float().sum().clamp(min=1.0)
    tar = (((score > 0.5) & mask).float().sum() / denom).item()
    mean_w = (weights.sum() / denom).item()
    return weights, {"tar": tar, "mean_weight": mean_w}
