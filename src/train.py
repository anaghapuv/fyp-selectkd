"""
train.py -- Vanilla token-level KD (uniform loss over all positions).
Memory-efficient, gradient-clipped, NaN-guarded.
"""
import os
import sys
import time
import argparse
from pathlib import Path

import yaml
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import wandb
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import build_dataloader


def vanilla_kd_loss(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                    labels, temperature=1.0, loss_type="forward_kl"):
    B, T, V = student_logits.shape
    K = teacher_topk_logprobs.shape[-1]
    device = student_logits.device

    mask = (labels != -100)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    student_logits_scaled = student_logits / temperature
    lse = torch.logsumexp(student_logits_scaled, dim=-1, keepdim=True)

    student_at_topk = torch.gather(
        student_logits_scaled, dim=-1,
        index=teacher_topk_indices.to(device)
    )
    student_log_probs_topk = student_at_topk - lse

    teacher_probs_topk = F.softmax(teacher_topk_logprobs.float() / temperature, dim=-1)
    teacher_probs_topk = teacher_probs_topk.clamp(min=1e-9)

    if loss_type == "forward_kl":
        log_p = torch.log(teacher_probs_topk)
        loss_per_token = (teacher_probs_topk * (log_p - student_log_probs_topk)).sum(dim=-1)
    elif loss_type == "reverse_kl":
        student_probs_topk = student_log_probs_topk.exp().clamp(min=1e-9)
        log_p = torch.log(teacher_probs_topk)
        loss_per_token = (student_probs_topk * (student_log_probs_topk - log_p)).sum(dim=-1)
    elif loss_type == "hard_ce":
        teacher_argmax = teacher_topk_indices[:, :, 0]
        loss_per_token = F.cross_entropy(
            student_logits.reshape(-1, V),
            teacher_argmax.reshape(-1).to(device),
            reduction="none",
        ).reshape(B, T)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    loss_per_token = loss_per_token * mask.float()
    loss = loss_per_token.sum() / mask.sum().clamp(min=1)
    return loss


def train(config, args):
    torch.manual_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[A] Device: {device}")
    if device.type == "cuda":
        print(f"[A] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[A] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"[A] Loading student: {config['student_model']}")
    tokenizer = AutoTokenizer.from_pretrained(config["student_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        config["student_model"],
        torch_dtype=torch.bfloat16 if config["dtype"] == "bfloat16" else torch.float16 if config["dtype"] == "float16" else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    student.train()
    print(f"[A] Student params: {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M")

    dataloader = build_dataloader(config, tokenizer)
    print(f"[A] DataLoader: {len(dataloader)} batches")

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["max_steps"], eta_min=1e-7
    )

    if not args.no_wandb:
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

    print(f"[A] Starting training for {config['max_steps']} steps")
    global_step = 0
    running_loss = 0.0
    skipped_steps = 0
    t_start = time.time()

    student.zero_grad()
    pbar = tqdm(total=config["max_steps"], desc="train")

    while global_step < config["max_steps"]:
        for batch in dataloader:
            if global_step >= config["max_steps"]:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            teacher_topk_logprobs = batch["teacher_topk_logprobs"].to(device)
            teacher_topk_indices = batch["teacher_topk_indices"].to(device)

            outputs = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            student_logits = outputs.logits

            loss = vanilla_kd_loss(
                student_logits=student_logits,
                teacher_topk_logprobs=teacher_topk_logprobs,
                teacher_topk_indices=teacher_topk_indices,
                labels=labels,
                temperature=config["kd_temperature"],
                loss_type=config["loss_type"],
            )

            if torch.isnan(loss) or torch.isinf(loss):
                skipped_steps += 1
                student.zero_grad()
                global_step += 1
                pbar.update(1)
                continue

            loss_scaled = loss / config["grad_accum_steps"]
            loss_scaled.backward()

            running_loss += loss.item()

            if (global_step + 1) % config["grad_accum_steps"] == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    student.parameters(), config["grad_clip"]
                )
                optimizer.step()
                scheduler.step()
                student.zero_grad()

                if global_step % config["log_every"] == 0:
                    elapsed = time.time() - t_start
                    tok_per_sec = (global_step + 1) * config["batch_size"] * config["grad_accum_steps"] * config["max_seq_len"] / max(elapsed, 1e-6)
                    avg_loss = running_loss / max(config["log_every"], 1)
                    lr = scheduler.get_last_lr()[0]
                    print(f"[A] step {global_step} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                          f"grad_norm {grad_norm:.3f} | skipped {skipped_steps} | tok/s {tok_per_sec:.0f}")
                    if use_wandb:
                        wandb.log({
                            "train/loss": avg_loss,
                            "train/lr": lr,
                            "train/grad_norm": float(grad_norm),
                            "train/tokens_per_sec": tok_per_sec,
                            "train/skipped_steps": skipped_steps,
                            "train/step": global_step,
                        }, step=global_step)
                    running_loss = 0.0

                if global_step > 0 and global_step % config["save_every"] == 0:
                    ckpt_path = output_dir / f"step_{global_step}"
                    ckpt_path.mkdir(parents=True, exist_ok=True)
                    student.save_pretrained(ckpt_path)
                    tokenizer.save_pretrained(ckpt_path)
                    print(f"[A] Checkpoint saved: {ckpt_path}")

            global_step += 1
            pbar.update(1)

    pbar.close()

    final_path = output_dir / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"[A] Final checkpoint: {final_path}")

    if use_wandb:
        wandb.finish()

    print(f"[A] Done. Total time: {(time.time() - t_start) / 60:.1f} min")
    print(f"[A] Skipped {skipped_steps} steps due to NaN/Inf loss")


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