"""
losses_v2.py -- Corrected top-K knowledge distillation and hybrid SFT+KD losses.

Fixes three mathematical/implementation bugs in the original train.py:
1. Top-K probability renormalization mismatch:
   Original code applied F.softmax(teacher_topk_logprobs) while using full-vocab
   logsumexp for the student, forcing teacher top-K to sum to 1.0 while student
   top-K summed to < 1.0 (making reverse_kl negative and penalizing any student
   tail mass). Here we augment the top-K distribution with an explicit (K+1)-th
   tail bucket (p_tail = 1 - sum(p_topk), q_tail = 1 - sum(q_topk)) at T=1.0, or
   symmetric top-K softmax + T^2 scaling when T != 1.0, guaranteeing every
   divergence (forward_kl, reverse_kl, jsd, skew_kl) is strictly >= 0.
2. Missing ground-truth SFT anchor:
   Pure off-policy KD without cross-entropy on the ground-truth tokens caused an
   already-aligned Instruct student (41.77% GSM8K) to drift. We compute exact
   full-vocab CE directly from the already-computed logsumexp (zero extra
   [B, T, V] memory allocation!) and combine:
       L = (1 - kd_lambda) * L_CE + kd_lambda * L_KD
3. Gradient scale inflation in selective KD:
   Original selective_kd_loss divided by w.sum(), multiplying gradients on
   accepted tokens when weights were small. Here weights are normalized to have
   mean 1.0 over valid tokens (or averaged over mask.sum()), preserving stable
   gradient scale across all selective modes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _topk_with_tail_distributions(
    student_logits_shifted: torch.Tensor,  # [B, T', V] (float32)
    teacher_topk_logprobs: torch.Tensor,   # [B, T', K] (float32)
    teacher_topk_indices: torch.Tensor,    # [B, T', K] (int64)
    temperature: float = 1.0,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact (K+1)-bin distributions (top-K + tail bucket) and full-vocab lse.

    Returns:
        p_full:     [B, T', K+1] teacher probabilities (sums to 1.0 along dim=-1)
        log_p_full: [B, T', K+1] log(p_full)
        q_full:     [B, T', K+1] student probabilities (sums to 1.0 along dim=-1)
        log_q_full: [B, T', K+1] log(q_full)
        lse_t1:     [B, T', 1]   full-vocab logsumexp of unscaled student logits
    """
    teacher_lp = teacher_topk_logprobs.float()
    idx = teacher_topk_indices.to(student_logits_shifted.device)

    # Unscaled full-vocab logsumexp (reused for exact CE with zero extra memory)
    lse_t1 = torch.logsumexp(student_logits_shifted, dim=-1, keepdim=True)

    if abs(temperature - 1.0) < 1e-6:
        # Exact full-vocab teacher probabilities at top-K
        p_topk = teacher_lp.exp().clamp(min=0.0, max=1.0)
        p_mass = p_topk.sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
        # If fp16 rounding pushed sum slightly > 1, renormalize p_topk cleanly
        over = p_topk.sum(dim=-1, keepdim=True) > (1.0 - eps)
        p_topk = torch.where(over, p_topk * ((1.0 - eps) / p_topk.sum(dim=-1, keepdim=True).clamp(min=eps)), p_topk)
        p_tail = (1.0 - p_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
        p_full = torch.cat([p_topk, p_tail], dim=-1)
        log_p_full = p_full.clamp(min=eps).log()

        # Exact full-vocab student probabilities at the same teacher top-K indices + tail
        student_at_topk = torch.gather(student_logits_shifted, dim=-1, index=idx)
        log_q_topk = student_at_topk - lse_t1
        q_topk = log_q_topk.exp().clamp(min=0.0, max=1.0)
        q_tail = (1.0 - q_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
        q_full = torch.cat([q_topk, q_tail], dim=-1)
        log_q_full = torch.cat([log_q_topk, q_tail.log()], dim=-1)
    else:
        # Temperature-scaled symmetric support over top-K + power-scaled tail mass
        # First compute unscaled tail mass from teacher cache, then temperature-scale
        p_unscaled_mass = teacher_lp.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - eps)
        p_unscaled_tail_lp = (1.0 - p_unscaled_mass).clamp(min=eps).log()
        p_logits_ext = torch.cat([teacher_lp, p_unscaled_tail_lp], dim=-1) / temperature
        log_p_full = F.log_softmax(p_logits_ext, dim=-1)
        p_full = log_p_full.exp()

        scaled_logits = student_logits_shifted / temperature
        lse_scaled = torch.logsumexp(scaled_logits, dim=-1, keepdim=True)
        student_at_topk = torch.gather(scaled_logits, dim=-1, index=idx)
        log_q_topk = student_at_topk - lse_scaled
        q_topk = log_q_topk.exp().clamp(min=0.0, max=1.0)
        q_tail = (1.0 - q_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
        q_full = torch.cat([q_topk, q_tail], dim=-1)
        log_q_full = torch.cat([log_q_topk, q_tail.log()], dim=-1)

    return p_full, log_p_full, q_full, log_q_full, lse_t1


def kd_divergence_per_token(
    p_full: torch.Tensor,
    log_p_full: torch.Tensor,
    q_full: torch.Tensor,
    log_q_full: torch.Tensor,
    loss_type: str = "jsd",
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.2,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute non-negative per-token divergence [B, T'] from (K+1) distributions."""
    if loss_type == "forward_kl":
        div = (p_full * (log_p_full - log_q_full)).sum(dim=-1)
    elif loss_type == "reverse_kl":
        div = (q_full * (log_q_full - log_p_full)).sum(dim=-1)
    elif loss_type == "jsd":
        # Generalized Jensen-Shannon Divergence: beta * KL(p || m) + (1-beta) * KL(q || m)
        m = (jsd_beta * p_full + (1.0 - jsd_beta) * q_full).clamp(min=eps)
        log_m = m.log()
        kl_pm = (p_full * (log_p_full - log_m)).sum(dim=-1)
        kl_qm = (q_full * (log_q_full - log_m)).sum(dim=-1)
        div = jsd_beta * kl_pm + (1.0 - jsd_beta) * kl_qm
    elif loss_type == "skew_kl":
        # DistiLLM Skew Forward KL: KL(p || alpha*p + (1-alpha)*q)
        m = (skew_alpha * p_full + (1.0 - skew_alpha) * q_full).clamp(min=eps)
        div = (p_full * (log_p_full - m.log())).sum(dim=-1)
    elif loss_type == "skew_rkl":
        # DistiLLM Skew Reverse KL: KL(q || alpha*q + (1-alpha)*p)
        m = (skew_alpha * q_full + (1.0 - skew_alpha) * p_full).clamp(min=eps)
        div = (q_full * (log_q_full - m.log())).sum(dim=-1)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return div.clamp(min=0.0)


def compute_hybrid_kd_loss(
    student_logits: torch.Tensor,        # [B, T, V]
    teacher_topk_logprobs: torch.Tensor, # [B, T, K]
    teacher_topk_indices: torch.Tensor,  # [B, T, K]
    labels: torch.Tensor,                # [B, T]
    weights: torch.Tensor | None = None, # [B, T-1] shifted weights, or None for uniform
    temperature: float = 1.0,
    loss_type: str = "jsd",
    kd_lambda: float = 0.5,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.2,
    weight_sft: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute hybrid SFT + KD loss with exact alignment and stable normalization.

    Alignment:
        Logits and teacher predictions at index t (0..T-2) predict token t+1,
        masked by (labels[:, 1:] != -100).

    Returns:
        loss:  scalar Tensor
        stats: dict with detached float diagnostics (ce_loss, kd_loss, total_loss)
    """
    logits_s = student_logits[:, :-1].float()
    t_lp_s = teacher_topk_logprobs[:, :-1]
    t_ix_s = teacher_topk_indices[:, :-1]
    target_ids = labels[:, 1:]
    mask = (target_ids != -100)
    mask_f = mask.float()
    denom = mask_f.sum().clamp(min=1.0)

    if mask.sum() == 0:
        zero = logits_s.sum() * 0.0
        return zero, {"ce_loss": 0.0, "kd_loss": 0.0, "total_loss": 0.0}

    if loss_type == "hard_ce":
        # Kept for completeness: CE toward teacher top-1
        teacher_argmax = t_ix_s[:, :, 0].to(logits_s.device)
        lse_t1 = torch.logsumexp(logits_s, dim=-1, keepdim=True)
        t_logit = torch.gather(logits_s, dim=-1, index=teacher_argmax.unsqueeze(-1)).squeeze(-1)
        kd_per_token = lse_t1.squeeze(-1) - t_logit
    else:
        p_full, log_p_full, q_full, log_q_full, lse_t1 = _topk_with_tail_distributions(
            logits_s, t_lp_s, t_ix_s, temperature=temperature
        )
        kd_per_token = kd_divergence_per_token(
            p_full, log_p_full, q_full, log_q_full,
            loss_type=loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha,
        )
        if abs(temperature - 1.0) >= 1e-6:
            kd_per_token = kd_per_token * (temperature ** 2)

    # Exact full-vocab ground-truth SFT cross-entropy from already-computed lse_t1
    safe_targets = target_ids.clamp(min=0).to(logits_s.device)
    gold_logits = torch.gather(logits_s, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    ce_per_token = (lse_t1.squeeze(-1) - gold_logits).clamp(min=0.0)

    if weights is None:
        kd_w = mask_f
        ce_w = mask_f
    else:
        # Normalize weights over valid tokens so mean weight == 1.0 (stable gradient scale)
        raw_w = weights.float() * mask_f
        mean_w = raw_w.sum() / denom
        norm_w = torch.where(mean_w > 1e-6, raw_w / mean_w, mask_f)
        kd_w = norm_w
        ce_w = norm_w if weight_sft else mask_f

    ce_loss = (ce_per_token * ce_w).sum() / denom
    kd_loss = (kd_per_token * kd_w).sum() / denom
    total_loss = (1.0 - kd_lambda) * ce_loss + kd_lambda * kd_loss

    stats = {
        "ce_loss": float(ce_loss.detach().item()),
        "kd_loss": float(kd_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
    }
    return total_loss, stats
