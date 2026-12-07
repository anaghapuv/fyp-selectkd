"""
test_v2_pipeline.py -- Verification suite for SelectKD v2 fixes.

Runs syntax & config checks even in CPU-only environments without torch,
and runs full PyTorch tensor/gradient/alignment/loss verification whenever
PyTorch is available (e.g., in Google Colab).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

V2_PYTHON_FILES = [
    "src/losses_v2.py",
    "src/selector_v2.py",
    "src/prepare_teacher_cot.py",
    "src/train_v2.py",
    "scripts/train_selector_v2.py",
    "scripts/plot_results_v2.py",
    "eval_v2.py",
]

V2_CONFIG_FILES = [
    "configs_v2/config_v2_uniform_jsd.yaml",
    "configs_v2/config_v2_fixed_k1.yaml",
    "configs_v2/config_v2_context_aware.yaml",
    "configs_v2/config_v2_log_features.yaml",
    "configs_v2/config_v2_learned.yaml",
    "configs_v2/config_v2_clean_mix_uniform.yaml",
]


def test_syntax_and_files() -> None:
    for rel in V2_PYTHON_FILES:
        path = ROOT / rel
        assert path.exists(), f"Missing file: {rel}"
        ast.parse(path.read_text(encoding="utf-8"), filename=rel)

    for rel in V2_CONFIG_FILES:
        path = ROOT / rel
        assert path.exists(), f"Missing config: {rel}"

    nb_path = ROOT / "SelectKD_Colab_Pro_Experiments.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in nb and len(nb["cells"]) >= 6, "Notebook malformed"
    print("[PASS] Syntax, file existence, and notebook JSON checks passed.")


def test_torch_math_and_alignment() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("[SKIP] PyTorch not installed in this environment; skipping tensor checks.")
        return

    from src.losses_v2 import _topk_with_tail_distributions, compute_hybrid_kd_loss, kd_divergence_per_token
    from src.selector_v2 import (
        FEATURE_DIM,
        StandardizedTokenImportanceMLP,
        extract_shifted_features,
        select_context_aware,
        select_fixed_v2,
    )

    torch.manual_seed(0)
    B, T, V, K = 2, 16, 128, 20
    student_logits = torch.randn(B, T, V, requires_grad=True)
    full_t_logits = torch.randn(B, T, V)
    full_t_lp = F.log_softmax(full_t_logits, dim=-1)
    topk_lp, topk_ix = full_t_lp.topk(K, dim=-1)

    labels = torch.randint(0, V, (B, T))
    prompt_len = 5
    labels[:, :prompt_len] = -100  # First answer token is at index 5 (predicted at t=4)

    # 1. Exact distribution sum == 1.0 and all divergences >= 0
    p_full, log_p_full, q_full, log_q_full, lse = _topk_with_tail_distributions(
        student_logits[:, :-1], topk_lp[:, :-1], topk_ix[:, :-1], temperature=1.0
    )
    assert torch.allclose(p_full.sum(dim=-1), torch.ones(B, T - 1), atol=1e-4)
    assert torch.allclose(q_full.sum(dim=-1), torch.ones(B, T - 1), atol=1e-4)

    for lt in ("forward_kl", "reverse_kl", "jsd", "skew_kl", "skew_rkl"):
        div = kd_divergence_per_token(p_full, log_p_full, q_full, log_q_full, loss_type=lt)
        assert (div >= -1e-6).all(), f"{lt} produced negative divergence: {div.min().item()}"

    # 2. Zero divergence when student == teacher
    p_same, lp_same, q_same, lq_same, _ = _topk_with_tail_distributions(
        full_t_logits[:, :-1], topk_lp[:, :-1], topk_ix[:, :-1], temperature=1.0
    )
    for lt in ("forward_kl", "reverse_kl", "jsd", "skew_kl", "skew_rkl"):
        div_same = kd_divergence_per_token(p_same, lp_same, q_same, lq_same, loss_type=lt)
        assert div_same.max().item() < 1e-4, f"{lt} not zero when p==q: {div_same.max().item()}"

    # 3. Exact CE match against F.cross_entropy
    ce_ref = F.cross_entropy(
        student_logits[:, :-1].reshape(-1, V),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ce_only, stats = compute_hybrid_kd_loss(
        student_logits, topk_lp, topk_ix, labels, kd_lambda=0.0
    )
    assert abs(loss_ce_only.item() - ce_ref.item()) < 1e-5, f"CE mismatch: {loss_ce_only.item()} vs {ce_ref.item()}"

    # 4. First answer token (t = prompt_len - 1) MUST NOT be zeroed out in selective weighting
    weights_fixed, tar_fixed = select_fixed_v2(student_logits, topk_ix, labels, k=1, beta=0.25)
    assert weights_fixed[:, prompt_len - 1].min().item() > 0.0, "First answer token was dropped!"
    assert (weights_fixed[:, :prompt_len - 1] == 0.0).all(), "Prompt tokens leaked into weights!"
    assert 0.0 <= tar_fixed <= 1.0

    # 5. Feature alignment + context-aware weights + backward pass
    class DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            mapping = {10: "3", 11: "+", 12: "=", 13: "42", 14: "####", 15: "\n"}
            return mapping.get(ids[0], "word")

    input_ids = torch.full((B, T), 20, dtype=torch.long)
    input_ids[:, prompt_len] = 10     # first answer token is digit '3'
    input_ids[:, prompt_len + 1] = 12 # '=' at prompt_len + 1
    input_ids[:, prompt_len + 2] = 13 # '42' follows '=' at prompt_len + 2 (predicted at t=prompt_len+1)
    input_ids[:, prompt_len + 3] = 14 # '####'

    feats, mask = extract_shifted_features(
        student_logits, topk_lp, topk_ix, input_ids, labels, tokenizer=DummyTok()
    )
    assert feats.shape == (B, T - 1, FEATURE_DIM)
    assert feats[0, prompt_len - 1, 12].item() == 1.0, "Target digit feature misaligned at first answer token!"
    assert feats[0, prompt_len + 1, 10].item() == 1.0, "follows_eq feature misaligned!"
    assert feats[0, prompt_len + 2, 14].item() == 1.0, "after_hash feature misaligned!"

    w_ctx, ctx_stats = select_context_aware(feats, mask)
    assert w_ctx[:, prompt_len - 1].min().item() > 0.0, "First answer token dropped in context_aware!"

    total_loss, _ = compute_hybrid_kd_loss(
        student_logits, topk_lp, topk_ix, labels, weights=w_ctx, loss_type="jsd", kd_lambda=0.5
    )
    total_loss.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()

    # 6. Standardized MLP check
    mlp = StandardizedTokenImportanceMLP(n_features=FEATURE_DIM, hidden=32)
    out_mlp = mlp(feats)
    assert out_mlp.shape == (B, T - 1) and (out_mlp >= 0).all() and (out_mlp <= 1).all()

    print("[PASS] PyTorch loss, alignment, masking, gradient, and MLP tests passed.")


if __name__ == "__main__":
    test_syntax_and_files()
    test_torch_math_and_alignment()
