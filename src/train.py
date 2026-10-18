"""
train.py -- Token-level KD training loop.

Modes (config-driven):
    use_selective: false                    -> vanilla KD (uniform loss)
    use_selective: true,
      select_mode: "greedy"                 -> fixed-rule SelecTKD
      select_mode: "spec"                   -> fixed-rule SelecTKD (speculative)
      select_mode: "learned"                -> MLP hard filter
      select_mode: "adaptive_beta"          -> MLP per-token up-weight

Optional: pushes each checkpoint to HuggingFace Hub so Kaggle sessions
that die mid-run still leave persistent artifacts. Set config key
`hf_push_repo` to a model repo id (e.g. "anaghapuv/adaptive-beta-v2-kaggle").
"""
import os
import sys
import time
import argparse
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import build_dataloader

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

FEATURE_DIM = 16


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def kd_loss_per_token(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                      labels, temperature=1.0, loss_type="forward_kl"):
    student_logits = student_logits[:, :-1]
    teacher_topk_logprobs = teacher_topk_logprobs[:, :-1]
    teacher_topk_indices = teacher_topk_indices[:, :-1]
    mask = (labels[:, 1:] != -100)

    B, T, V = student_logits.shape
    device = student_logits.device

    if mask.sum() == 0:
        return torch.zeros(B, T, device=device), mask

    if loss_type == "hard_ce":
        teacher_argmax = teacher_topk_indices[:, :, 0]
        loss_per_token = F.cross_entropy(
            student_logits.reshape(-1, V),
            teacher_argmax.reshape(-1).to(device),
            reduction="none",
        ).reshape(B, T)
    elif loss_type in ("forward_kl", "reverse_kl"):
        student_logits_scaled = student_logits / temperature if temperature != 1.0 else student_logits
        lse = torch.logsumexp(student_logits_scaled, dim=-1, keepdim=True)
        student_at_topk = torch.gather(
            student_logits_scaled, dim=-1, index=teacher_topk_indices.to(device)
        )
        student_log_probs_topk = student_at_topk - lse
        teacher_probs_topk = F.softmax(teacher_topk_logprobs.float() / temperature, dim=-1)
        teacher_probs_topk = teacher_probs_topk.clamp(min=1e-9)
        log_p = torch.log(teacher_probs_topk)
        if loss_type == "forward_kl":
            loss_per_token = (teacher_probs_topk * (log_p - student_log_probs_topk)).sum(dim=-1)
        else:
            student_probs_topk = student_log_probs_topk.exp().clamp(min=1e-9)
            loss_per_token = (student_probs_topk * (student_log_probs_topk - log_p)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return loss_per_token, mask


def vanilla_kd_loss(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                    labels, temperature=1.0, loss_type="forward_kl"):
    loss_per_token, mask = kd_loss_per_token(
        student_logits, teacher_topk_logprobs, teacher_topk_indices, labels,
        temperature=temperature, loss_type=loss_type,
    )
    loss_per_token = loss_per_token * mask.float()
    return loss_per_token.sum() / mask.sum().clamp(min=1)


def selective_kd_loss(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                      labels, weights, temperature=1.0, loss_type="forward_kl"):
    loss_per_token, mask = kd_loss_per_token(
        student_logits, teacher_topk_logprobs, teacher_topk_indices, labels,
        temperature=temperature, loss_type=loss_type,
    )
    w = weights[:, :-1] * mask.float()
    loss_per_token = loss_per_token * w
    return loss_per_token.sum() / w.sum().clamp(min=1)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def extract_features(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                     input_ids=None, tokenizer=None):
    with torch.no_grad():
        student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
        student_probs = student_log_probs.exp()
        student_entropy = -(student_probs * student_log_probs).sum(dim=-1)

        teacher_probs = F.softmax(teacher_topk_logprobs.float(), dim=-1)
        teacher_log_probs = torch.log(teacher_probs.clamp(min=1e-9))
        teacher_entropy = -(teacher_probs * teacher_log_probs).sum(dim=-1)
        teacher_max_prob = teacher_probs.max(dim=-1).values

        student_argmax = student_logits.argmax(dim=-1, keepdim=True)
        teacher_argmax = teacher_topk_indices[:, :, 0:1]
        argmax_agree = (student_argmax == teacher_argmax).float().squeeze(-1)
        in_top5 = (teacher_topk_indices[:, :, :5] == student_argmax).any(dim=-1).float()
        in_top50 = (teacher_topk_indices == student_argmax).any(dim=-1).float()

        teacher_top1 = teacher_topk_indices[:, :, 0]
        teacher_top1_student_logprob = torch.gather(
            student_log_probs, dim=-1, index=teacher_top1.unsqueeze(-1)
        ).squeeze(-1)
        import math
        norm_factor = math.log(student_logits.shape[-1])
        teacher_top1_student_rank = (teacher_top1_student_logprob / norm_factor).clamp(min=-1.0, max=0.0)

        student_log_probs_topk = torch.gather(
            student_log_probs, dim=-1, index=teacher_topk_indices
        )
        per_token_kl = (teacher_probs * (teacher_log_probs - student_log_probs_topk)).sum(dim=-1)

        B, T = student_logits.shape[:2]
        device = student_logits.device

        rel_pos = torch.arange(T, device=device).float() / max(T - 1, 1)
        rel_pos = rel_pos.unsqueeze(0).expand(B, T)

        dist_newline = torch.zeros(B, T, device=device)
        follows_eq   = torch.zeros(B, T, device=device)
        in_num_expr  = torch.zeros(B, T, device=device)
        is_digit_tok = torch.zeros(B, T, device=device)
        is_operator  = torch.zeros(B, T, device=device)
        after_hash   = torch.zeros(B, T, device=device)
        step_idx     = torch.zeros(B, T, device=device)

        if input_ids is not None and tokenizer is not None:
            operators = set("+-*/=<>")
            ids = input_ids.cpu().tolist()
            decode_cache = {}
            for tok_id in set(t for seq in ids for t in seq):
                try:
                    decode_cache[tok_id] = tokenizer.decode([tok_id], skip_special_tokens=True)
                except Exception:
                    decode_cache[tok_id] = ""

            for b in range(B):
                last_newline = -1
                after_eq = False
                step_count = 0
                seen_hash = False
                for t in range(T):
                    tok = decode_cache.get(ids[b][t], "").strip()
                    if len(tok) == 0:
                        tok = " "
                    dist_newline[b, t] = float(t - last_newline) if last_newline >= 0 else float(t)
                    is_digit_tok[b, t] = 1.0 if tok.isdigit() else 0.0
                    is_operator[b, t]  = 1.0 if any(c in operators for c in tok) else 0.0
                    follows_eq[b, t]   = 1.0 if after_eq else 0.0
                    after_eq = tok.endswith("=")
                    in_num_expr[b, t]  = 1.0 if (is_digit_tok[b, t] or is_operator[b, t]) else 0.0
                    if "###" in tok:
                        seen_hash = True
                    after_hash[b, t] = 1.0 if seen_hash else 0.0
                    step_idx[b, t] = float(step_count)
                    if "\n" in tok:
                        last_newline = t
                        step_count += 1

        step_idx_norm     = step_idx / (step_idx.max() + 1e-6)
        dist_newline_norm = dist_newline / (T - 1 + 1e-6)

        features = torch.stack([
            student_entropy, teacher_entropy, teacher_max_prob,
            argmax_agree, in_top5, in_top50,
            teacher_top1_student_rank, per_token_kl,
            rel_pos, dist_newline_norm, follows_eq, in_num_expr,
            is_digit_tok, is_operator, after_hash, step_idx_norm,
        ], dim=-1)

        label = in_top5

    return features, label


# ---------------------------------------------------------------------------
# Checkpoint saving (local + optional HF push)
# ---------------------------------------------------------------------------
def save_checkpoint(student, tokenizer, path, hf_repo=None, hf_tag=None):
    path.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"[A] Checkpoint saved: {path}")

    if hf_repo is not None:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            tag = hf_tag if hf_tag is not None else path.name
            api.upload_folder(
                folder_path=str(path),
                repo_id=hf_repo,
                repo_type="model",
                path_in_repo=tag,
            )
            print(f"[A] Pushed to HF: {hf_repo}/{tag}")
        except Exception as e:
            print(f"[A] HF push failed (non-fatal): {type(e).__name__}: {e}")


def flush_feature_buffer(buffer, feature_dir, shard_idx):
    import numpy as np
    feats = np.concatenate([b["features"].reshape(-1, FEATURE_DIM) for b in buffer], axis=0)
    masks = np.concatenate([b["loss_mask"].reshape(-1) for b in buffer], axis=0)
    feats = feats[masks]
    out_path = feature_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(out_path, features=feats.astype("float16"))
    print(f"[A] Feature shard written: {out_path}  shape={feats.shape}")
    return out_path


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------
def train(config, args):
    torch.manual_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[A] Device: {device}")
    if device.type == "cuda":
        print(f"[A] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[A] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    use_selective = bool(config.get("use_selective", False))
    select_mode = config.get("select_mode", "greedy")
    log_features = bool(config.get("log_features", False))
    feature_dir = Path(config.get("feature_dir", "data/features"))
    feature_flush_every = int(config.get("feature_flush_every", 500))
    hf_repo = config.get("hf_push_repo", None)
    if hf_repo:
        print(f"[A] HF push enabled -> {hf_repo}")

    if use_selective and select_mode in ("greedy", "spec"):
        from src.selector import select as fixed_select, compute_tar
        print(f"[A] Fixed-rule selective: k={config.get('select_k', 5)}, "
              f"beta={config.get('select_beta', 0.01)}, mode={select_mode}")

    mlp = None
    if use_selective and select_mode in ("learned", "adaptive_beta"):
        from src.selector import TokenImportanceMLP
        ckpt = config.get("selector_ckpt", None)
        if ckpt is None or not Path(ckpt).exists():
            raise FileNotFoundError(
                f"select_mode={select_mode} requires selector_ckpt. Got: {ckpt}"
            )
        mlp = TokenImportanceMLP(n_features=config.get("selector_n_features", FEATURE_DIM),
                                 hidden=config.get("selector_hidden", 64))
        mlp.load_state_dict(torch.load(ckpt, map_location=device))
        mlp.to(device).eval()
        print(f"[A] Learned selector loaded from {ckpt} (mode={select_mode})")

    if not use_selective:
        print(f"[A] Vanilla mode: uniform loss")

    if log_features:
        feature_dir.mkdir(parents=True, exist_ok=True)
        print(f"[A] Feature logging ON -> {feature_dir} (flush every {feature_flush_every} batches)")
        feature_buffer = []
        feature_shard_idx = 0

    compute_dtype = DTYPES[config["dtype"]]
    fp32_master = config.get("fp32_master_weights", True)
    use_autocast = device.type == "cuda" and fp32_master and compute_dtype == torch.bfloat16
    weight_dtype = torch.float32 if fp32_master else compute_dtype

    print(f"[A] Loading student: {config['student_model']}")
    tokenizer = AutoTokenizer.from_pretrained(config["student_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        config["student_model"],
        torch_dtype=weight_dtype,
        trust_remote_code=True,
    ).to(device)
    student.config.use_cache = False
    if config.get("gradient_checkpointing", True):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()
    print(f"[A] Student params: {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M | "
          f"weights {weight_dtype} | autocast {'bf16' if use_autocast else 'off'} | "
          f"grad ckpt {config.get('gradient_checkpointing', True)}")

    dataloader = build_dataloader(config, tokenizer)
    print(f"[A] DataLoader: {len(dataloader)} batches")

    max_steps = config["max_steps"]
    grad_accum = config["grad_accum_steps"]
    warmup_steps = config.get("warmup_steps", 0)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        fused=device.type == "cuda",
    )
    scheduler = get_scheduler(
        config.get("lr_scheduler", "cosine"), optimizer,
        num_warmup_steps=warmup_steps, num_training_steps=max_steps,
    )

    wandb = None
    if not args.no_wandb:
        import wandb
        wandb.init(
            project=config["wandb_project"],
            name=config["wandb_run_name"],
            config=config,
        )
        use_wandb = True
    else:
        use_wandb = False
        print("[A] W&B disabled")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_per_step = config["batch_size"] * grad_accum
    print(f"[A] Starting training for {max_steps} optimizer steps "
          f"({samples_per_step} samples/step, "
          f"{max_steps * samples_per_step / len(dataloader.dataset):.2f} epochs)")

    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_tar = 0.0
    running_count = 0
    skipped_batches = 0
    skipped_updates = 0
    tokens_seen = 0
    t_start = time.time()

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=max_steps, desc="train")
    position_ids_template = None

    while global_step < max_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            teacher_topk_logprobs = batch["teacher_topk_logprobs"].to(device, non_blocking=True)
            teacher_topk_indices = batch["teacher_topk_indices"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                outputs = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            student_logits = outputs.logits.float()

            features = None
            if log_features or (use_selective and select_mode in ("learned", "adaptive_beta")):
                features, _ = extract_features(
                    student_logits, teacher_topk_logprobs, teacher_topk_indices,
                    input_ids=input_ids, tokenizer=tokenizer,
                )

            if log_features:
                feature_buffer.append({
                    "features": features.cpu().numpy().astype("float16"),
                    "loss_mask": (labels != -100).cpu().numpy(),
                })
                if len(feature_buffer) >= feature_flush_every:
                    flush_feature_buffer(feature_buffer, feature_dir, feature_shard_idx)
                    feature_buffer = []
                    feature_shard_idx += 1

            if use_selective:
                B, T = labels.shape
                if position_ids_template is None or position_ids_template.shape[1] != T:
                    position_ids_template = torch.arange(T, device=device).unsqueeze(0).expand(B, T)

                if select_mode in ("greedy", "spec"):
                    weights, _ = fixed_select(
                        student_logits=student_logits,
                        teacher_topk_logprobs=teacher_topk_logprobs,
                        teacher_topk_indices=teacher_topk_indices,
                        labels=labels,
                        position_ids=position_ids_template,
                        k=config.get("select_k", 5),
                        beta=config.get("select_beta", 0.01),
                        mode=select_mode,
                    )
                    tar = compute_tar(weights, labels)

                elif select_mode == "learned":
                    with torch.no_grad():
                        pred = mlp(features)
                    beta = config.get("select_beta", 0.01)
                    weights = beta + (1.0 - beta) * pred
                    mask_t = (labels != -100).float()
                    tar = ((weights > 0.5).float() * mask_t).sum() / mask_t.sum().clamp(min=1)
                    tar = tar.item()

                elif select_mode == "adaptive_beta":
                    with torch.no_grad():
                        pred = mlp(features)
                    alpha = config.get("alpha", 1.0)
                    weights = 1.0 + alpha * pred
                    mask_t = (labels != -100).float()
                    tar = ((pred > 0.5).float() * mask_t).sum() / mask_t.sum().clamp(min=1)
                    tar = tar.item()

                else:
                    raise ValueError(f"Unknown select_mode: {select_mode}")

                loss = selective_kd_loss(
                    student_logits=student_logits,
                    teacher_topk_logprobs=teacher_topk_logprobs,
                    teacher_topk_indices=teacher_topk_indices,
                    labels=labels,
                    weights=weights,
                    temperature=config["kd_temperature"],
                    loss_type=config["loss_type"],
                )
                running_tar += tar

            else:
                loss = vanilla_kd_loss(
                    student_logits=student_logits,
                    teacher_topk_logprobs=teacher_topk_logprobs,
                    teacher_topk_indices=teacher_topk_indices,
                    labels=labels,
                    temperature=config["kd_temperature"],
                    loss_type=config["loss_type"],
                )

            micro_step += 1
            tokens_seen += int(attention_mask.sum())
            if torch.isfinite(loss):
                (loss / grad_accum).backward()
                running_loss += loss.item()
                running_count += 1
            else:
                skipped_batches += 1
            del outputs, loss, student_logits
            if features is not None:
                del features

            if micro_step % grad_accum != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), config["grad_clip"])
            if torch.isfinite(grad_norm):
                optimizer.step()
            else:
                skipped_updates += 1
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            pbar.update(1)

            if global_step % config["log_every"] == 0 or global_step == max_steps:
                elapsed = time.time() - t_start
                tok_per_sec = tokens_seen / max(elapsed, 1e-6)
                avg_loss = running_loss / max(running_count, 1)
                avg_tar = running_tar / max(running_count, 1) if use_selective else 0.0
                lr = scheduler.get_last_lr()[0]
                mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0

                if use_selective:
                    print(f"[A] step {global_step} | loss {avg_loss:.4f} | TAR {avg_tar:.4f} | "
                          f"lr {lr:.2e} | grad_norm {grad_norm:.3f} | "
                          f"skipped {skipped_batches}/{skipped_updates} | "
                          f"tok/s {tok_per_sec:.0f} | peak mem {mem_gb:.1f} GB")
                else:
                    print(f"[A] step {global_step} | loss {avg_loss:.4f} | "
                          f"lr {lr:.2e} | grad_norm {grad_norm:.3f} | "
                          f"skipped {skipped_batches}/{skipped_updates} | "
                          f"tok/s {tok_per_sec:.0f} | peak mem {mem_gb:.1f} GB")

                if use_wandb:
                    log_dict = {
                        "train/loss": avg_loss,
                        "train/lr": lr,
                        "train/grad_norm": float(grad_norm),
                        "train/tokens_per_sec": tok_per_sec,
                        "train/skipped_batches": skipped_batches,
                        "train/skipped_updates": skipped_updates,
                        "train/peak_mem_gb": mem_gb,
                        "train/step": global_step,
                    }
                    if use_selective:
                        log_dict["train/tar"] = avg_tar
                    wandb.log(log_dict, step=global_step)
                running_loss = 0.0
                running_tar = 0.0
                running_count = 0

            if global_step % config["save_every"] == 0 and global_step < max_steps:
                save_checkpoint(
                    student, tokenizer,
                    output_dir / f"step_{global_step}",
                    hf_repo=hf_repo, hf_tag=f"step_{global_step}",
                )

            if global_step >= max_steps:
                break

    pbar.close()

    if log_features and feature_buffer:
        flush_feature_buffer(feature_buffer, feature_dir, feature_shard_idx)

    final_path = output_dir / "final"
    save_checkpoint(
        student, tokenizer, final_path,
        hf_repo=hf_repo, hf_tag="final",
    )
    print(f"[A] Final checkpoint: {final_path}")

    if use_wandb:
        wandb.finish()

    print(f"[A] Done. Total time: {(time.time() - t_start) / 60:.1f} min")
    print(f"[A] Skipped {skipped_batches} micro-batches, {skipped_updates} updates")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train(config, args)


if __name__ == "__main__":
    main()