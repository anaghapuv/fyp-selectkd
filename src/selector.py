"""
selector.py -- SelecTKD fixed-rule token selection (Iteration 1)
and the learned MLP selector (Iteration 2).

Fixed-rule interface (locked):
    select(student_logits, teacher_topk_logprobs, teacher_topk_indices,
           labels, position_ids, k=5, beta=0.01, mode="greedy")
    returns weights [B, T] in {beta, 1}, loss_type str

Learned selector:
    TokenImportanceMLP(n_features, hidden)
    forward(features: [B, T, F]) -> [B, T] in [0, 1]

Author: Shreya (Iteration 1). MLP added for Iteration 2.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fixed-rule SelecTKD selector
# ---------------------------------------------------------------------------
def select(
    student_logits,           # [B, T, V]
    teacher_topk_logprobs,    # [B, T, K]
    teacher_topk_indices,     # [B, T, K]
    labels,                   # [B, T]
    position_ids,             # [B, T] or None
    k=5,
    beta=0.01,
    mode="greedy",
):
    """
    Returns:
        weights:    [B, T] float — per-token weight in {beta, 1}
        loss_type:  str — always "forward_kl"
    """
    B, T, V = student_logits.shape
    K = teacher_topk_indices.shape[-1]
    device = student_logits.device

    k = min(k, K)
    teacher_topk = teacher_topk_indices[:, :, :k]   # [B, T, k]

    if mode == "greedy":
        student_argmax = student_logits.argmax(dim=-1, keepdim=True)   # [B, T, 1]
        in_topk = (teacher_topk == student_argmax).any(dim=-1)         # [B, T]

    elif mode == "spec":
        student_probs = F.softmax(student_logits, dim=-1)              # [B, T, V]
        flat = student_probs.reshape(-1, V)
        sampled = torch.multinomial(flat, num_samples=k, replacement=True)
        sampled = sampled.reshape(B, T, k)                             # [B, T, k]

        sampled_expanded = sampled.unsqueeze(-1)                       # [B, T, k, 1]
        topk_expanded = teacher_topk.unsqueeze(2)                      # [B, T, 1, k]
        match = (topk_expanded == sampled_expanded)                    # [B, T, k, k]
        matched_any = match.any(dim=-1)                                # [B, T, k]

        q_at_sampled = torch.gather(student_probs, dim=-1, index=sampled)
        slot = match.float().argmax(dim=-1)
        p_log_at_sampled = torch.gather(teacher_topk_logprobs, dim=-1, index=slot)
        p_at_sampled = p_log_at_sampled.exp() * matched_any.float()

        acceptance = torch.clamp(p_at_sampled / q_at_sampled.clamp(min=1e-9), max=1.0)
        r = torch.rand_like(acceptance)
        in_topk = (r < acceptance).any(dim=-1)

    else:
        raise ValueError(f"Unknown select mode: {mode}")

    weights = beta + (1.0 - beta) * in_topk.float()
    mask = (labels != -100)
    weights = weights * mask.float()

    return weights, "forward_kl"


def compute_tar(weights, labels):
    """Token Acceptance Rate: fraction of completion tokens with weight > 0.5."""
    mask = (labels != -100).float()
    accepted = (weights > 0.5).float() * mask
    denom = mask.sum().clamp(min=1.0)
    return (accepted.sum() / denom).item()


# ---------------------------------------------------------------------------
# Learned selector (Iteration 2)
# ---------------------------------------------------------------------------
class TokenImportanceMLP(nn.Module):
    """Small MLP that predicts per-token acceptance probability from features."""
    def __init__(self, n_features=8, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, features):
        """features: [B, T, F] -> [B, T] in [0, 1]."""
        return torch.sigmoid(self.net(features)).squeeze(-1)
