"""
train.py -- Vanilla token-level KD (uniform loss over all positions).
Memory-efficient, gradient-clipped, NaN-guarded.

Step counting: max_steps, log_every, save_every, warmup_steps all count OPTIMIZER
steps (each one = grad_accum_steps micro-batches of batch_size samples).

Precision: by default the student keeps fp32 master weights and runs the forward
pass under bf16 autocast. Pure bf16 weights silently drop AdamW updates at
LR 1e-5 (bf16 has ~3 significant digits). Set fp32_master_weights: false to go
back to pure bf16 if memory is tight.
"""
import os
import sys
import time
import argparse
from pathlib import Path

# Reduces fragmentation OOMs on a 12 GB card; must be set before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import build_dataloader

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def vanilla_kd_loss(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                    labels, temperature=1.0, loss_type="forward_kl"):
    # Alignment contract (src/data.py): student logits and teacher entries at
    # position t both predict token t+1, so position t is trained iff
    # labels[t+1] is an answer token.
    student_logits = student_logits[:, :-1]
    teacher_topk_logprobs = teacher_topk_logprobs[:, :-1]
    teacher_topk_indices = teacher_topk_indices[:, :-1]
    mask = (labels[:, 1:] != -100)

    B, T, V = student_logits.shape
    device = student_logits.device

    if mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    if loss_type == "hard_ce":
        teacher_argmax = teacher_topk_indices[:, :, 0]
        loss_per_token = F.cross_entropy(
            student_logits.reshape(-1, V),
            teacher_argmax.reshape(-1).to(device),
            reduction="none",
        ).reshape(B, T)
    elif loss_type in ("forward_kl", "reverse_kl"):
        # Skip the [B, T, V] copy when T == 1.
        student_logits_scaled = student_logits / temperature if temperature != 1.0 else student_logits
        lse = torch.logsumexp(student_logits_scaled, dim=-1, keepdim=True)

        student_at_topk = torch.gather(
            student_logits_scaled, dim=-1,
            index=teacher_topk_indices.to(device)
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

    loss_per_token = loss_per_token * mask.float()
    loss = loss_per_token.sum() / mask.sum().clamp(min=1)
    return loss


def save_checkpoint(student, tokenizer, path):
    path.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"[A] Checkpoint saved: {path}")


def train(config, args):
    torch.manual_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[A] Device: {device}")
    if device.type == "cuda":
        print(f"[A] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[A] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    compute_dtype = DTYPES[config["dtype"]]
    fp32_master = config.get("fp32_master_weights", True)
    # fp16 autocast would need a GradScaler; only bf16 autocast is supported here.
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
    if warmup_steps >= max_steps:
        print(f"[A] WARNING: warmup_steps {warmup_steps} >= max_steps {max_steps}; LR never reaches its peak")

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        fused=device.type == "cuda",  # avoids foreach's param-sized temporaries
    )
    scheduler = get_scheduler(
        config.get("lr_scheduler", "cosine"), optimizer,
        num_warmup_steps=warmup_steps, num_training_steps=max_steps,
    )

    wandb = None
    if not args.no_wandb:
        # Imported lazily: wandb 0.17.8 needs distutils, which Python 3.12 dropped
        # (pip install setuptools fixes it), so --no-wandb runs shouldn't depend on it.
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
          f"({samples_per_step} samples/step, {max_steps * samples_per_step / len(dataloader.dataset):.2f} epochs)")
    global_step = 0      # optimizer steps
    micro_step = 0       # micro-batches (forward/backward passes)
    running_loss = 0.0   # summed over micro-batches since the last log
    running_count = 0
    skipped_batches = 0  # micro-batches with NaN/Inf loss (no backward)
    skipped_updates = 0  # optimizer steps skipped for NaN/Inf grad norm
    tokens_seen = 0
    t_start = time.time()

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=max_steps, desc="train")

    while global_step < max_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            teacher_topk_logprobs = batch["teacher_topk_logprobs"].to(device, non_blocking=True)
            teacher_topk_indices = batch["teacher_topk_indices"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
                outputs = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            loss = vanilla_kd_loss(
                student_logits=outputs.logits.float(),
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
                # Drop only this micro-batch; keep the gradients already accumulated.
                skipped_batches += 1
            del outputs, loss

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
                lr = scheduler.get_last_lr()[0]
                mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                print(f"[A] step {global_step} | loss {avg_loss:.4f} | lr {lr:.2e} | "
                      f"grad_norm {grad_norm:.3f} | skipped {skipped_batches}/{skipped_updates} | "
                      f"tok/s {tok_per_sec:.0f} | peak mem {mem_gb:.1f} GB")
                if use_wandb:
                    wandb.log({
                        "train/loss": avg_loss,
                        "train/lr": lr,
                        "train/grad_norm": float(grad_norm),
                        "train/tokens_per_sec": tok_per_sec,
                        "train/skipped_batches": skipped_batches,
                        "train/skipped_updates": skipped_updates,
                        "train/peak_mem_gb": mem_gb,
                        "train/step": global_step,
                    }, step=global_step)
                running_loss = 0.0
                running_count = 0

            if global_step % config["save_every"] == 0 and global_step < max_steps:
                save_checkpoint(student, tokenizer, output_dir / f"step_{global_step}")

            if global_step >= max_steps:
                break

    pbar.close()

    final_path = output_dir / "final"
    save_checkpoint(student, tokenizer, final_path)
    print(f"[A] Final checkpoint: {final_path}")

    if use_wandb:
        wandb.finish()

    print(f"[A] Done. Total time: {(time.time() - t_start) / 60:.1f} min")
    print(f"[A] Skipped {skipped_batches} micro-batches (NaN/Inf loss) and "
          f"{skipped_updates} updates (NaN/Inf grad norm)")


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
