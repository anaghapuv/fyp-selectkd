"""
train_v2.py -- Improved, resumable token-level KD training loop (v2).

Preserves compatibility with CachedLogitDataset (src/data.py) while fixing all
bugs in the original train.py:
- Tail-augmented exact (K+1) top-K divergences (jsd, skew_kl, skew_rkl, forward_kl, reverse_kl)
- Hybrid SFT + KD loss (prevents drift from already-aligned Instruct baseline)
- Exact shifted mask alignment (first answer token is never dropped)
- Context-aware & corrected fixed/learned selective weighting without gradient blowup
- Auto GPU precision (bf16 on Ampere/Ada, fp16 + GradScaler on Turing T4)
- Full checkpoint saving + `--resume auto` for Google Colab / Drive workflows
- Structured JSONL metric logging (`metrics_history.jsonl`) for report figures
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import build_dataloader
from src.losses_v2 import compute_hybrid_kd_loss
from src.selector_v2 import (
    FEATURE_DIM,
    StandardizedTokenImportanceMLP,
    extract_shifted_features,
    select_context_aware,
    select_fixed_v2,
    select_learned_v2,
)


def resolve_precision(config: dict, device: torch.device) -> tuple[torch.dtype, bool, bool]:
    """Return (autocast_dtype, use_autocast, use_fp16_scaler)."""
    if device.type != "cuda":
        return torch.float32, False, False

    req = str(config.get("dtype", "auto")).lower()
    if req == "auto":
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif req == "bfloat16":
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if compute_dtype == torch.float16:
            print("[v2] GPU lacks native bf16; falling back to fp16 + GradScaler.")
    elif req == "float16":
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    fp32_master = bool(config.get("fp32_master_weights", True))
    use_autocast = fp32_master and compute_dtype in (torch.bfloat16, torch.float16)
    use_scaler = use_autocast and (compute_dtype == torch.float16)
    return compute_dtype, use_autocast, use_scaler


def save_full_checkpoint(
    path: Path,
    student,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    state: dict,
    is_final: bool = False,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(path)
    tokenizer.save_pretrained(path)

    trainer_state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "global_step": state["global_step"],
        "micro_step": state["micro_step"],
        "tokens_seen": state["tokens_seen"],
        "skipped_batches": state["skipped_batches"],
        "skipped_updates": state["skipped_updates"],
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    torch.save(trainer_state, path / "trainer_state.pt")
    if is_final:
        (path / "training_done.json").write_text(
            json.dumps({"global_step": state["global_step"], "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2),
            encoding="utf-8",
        )
    print(f"[v2] Saved checkpoint -> {path} (step {state['global_step']})")


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    step_dirs = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("step_") and (p / "trainer_state.pt").exists():
            try:
                step_num = int(p.name.split("_", 1)[1])
                step_dirs.append((step_num, p))
            except ValueError:
                pass
    if not step_dirs:
        return None
    step_dirs.sort(key=lambda x: x[0])
    return step_dirs[-1][1]


def flush_feature_buffer_v2(buffer: list[dict], feature_dir: Path, shard_idx: int) -> Path:
    feats = np.concatenate([b["features"].reshape(-1, FEATURE_DIM) for b in buffer], axis=0)
    masks = np.concatenate([b["mask"].reshape(-1) for b in buffer], axis=0)
    teacher_top1 = np.concatenate([b["teacher_top1_correct"].reshape(-1) for b in buffer], axis=0)
    student_gold_p = np.concatenate([b["student_gold_prob"].reshape(-1) for b in buffer], axis=0)
    teacher_gold_p = np.concatenate([b["teacher_gold_prob"].reshape(-1) for b in buffer], axis=0)

    out_path = feature_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(
        out_path,
        features=feats[masks].astype("float16"),
        teacher_top1_correct=teacher_top1[masks].astype("float16"),
        student_gold_prob=student_gold_p[masks].astype("float16"),
        teacher_gold_prob=teacher_gold_p[masks].astype("float16"),
    )
    print(f"[v2] Feature shard written: {out_path}  n={int(masks.sum())}")
    return out_path


def train(config: dict, args: argparse.Namespace) -> None:
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v2] Device: {device}")
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[v2] GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / "final"

    # Check if already finished
    resume_ckpt: Path | None = None
    if args.resume == "auto":
        if (final_path / "training_done.json").exists():
            print(f"[v2] Run already completed at {final_path}. Skipping (delete training_done.json to re-run).")
            return
        resume_ckpt = find_latest_checkpoint(output_dir)
    elif args.resume:
        resume_ckpt = Path(args.resume)
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

    use_selective = bool(config.get("use_selective", False))
    select_mode = str(config.get("select_mode", "context_aware"))
    log_features = bool(config.get("log_features", False))
    feature_dir = Path(config.get("feature_dir", "data/features_v2_aligned"))
    feature_flush_every = int(config.get("feature_flush_every", 500))

    mlp = None
    if use_selective and select_mode == "learned_v2":
        ckpt = config.get("selector_ckpt")
        if ckpt is None or not Path(ckpt).exists():
            raise FileNotFoundError(f"select_mode=learned_v2 requires selector_ckpt, got: {ckpt}")
        mlp = StandardizedTokenImportanceMLP(
            n_features=int(config.get("selector_n_features", FEATURE_DIM)),
            hidden=int(config.get("selector_hidden", 64)),
        )
        mlp.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        mlp.to(device).eval()
        print(f"[v2] Loaded StandardizedTokenImportanceMLP from {ckpt}")

    if log_features:
        feature_dir.mkdir(parents=True, exist_ok=True)
        feature_buffer: list[dict] = []
        feature_shard_idx = 0

    compute_dtype, use_autocast, use_scaler = resolve_precision(config, device)
    fp32_master = bool(config.get("fp32_master_weights", True))
    weight_dtype = torch.float32 if fp32_master else compute_dtype

    model_source = str(resume_ckpt) if resume_ckpt is not None else config["student_model"]
    print(f"[v2] Loading student from: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(
        model_source, torch_dtype=weight_dtype, trust_remote_code=True
    ).to(device)
    student.config.use_cache = False
    if config.get("gradient_checkpointing", True):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()

    print(
        f"[v2] Student: {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M | "
        f"master={weight_dtype} | autocast={compute_dtype if use_autocast else 'off'} | "
        f"scaler={use_scaler} | selective={use_selective} ({select_mode if use_selective else 'uniform'})"
    )

    dataloader = build_dataloader(config, tokenizer)
    max_steps = int(config["max_steps"])
    grad_accum = int(config["grad_accum_steps"])
    warmup_steps = int(config.get("warmup_steps", 50))
    log_every = int(config.get("log_every", 10))
    save_every = int(config.get("save_every", 500))

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.01)),
        fused=(device.type == "cuda" and not use_scaler),
    )
    scheduler = get_scheduler(
        config.get("lr_scheduler", "cosine"),
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    global_step = 0
    micro_step = 0
    tokens_seen = 0
    skipped_batches = 0
    skipped_updates = 0

    if resume_ckpt is not None:
        state_dict = torch.load(resume_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state_dict["optimizer"])
        scheduler.load_state_dict(state_dict["scheduler"])
        if use_scaler and state_dict.get("scaler") is not None:
            scaler.load_state_dict(state_dict["scaler"])
        global_step = int(state_dict["global_step"])
        micro_step = int(state_dict["micro_step"])
        tokens_seen = int(state_dict["tokens_seen"])
        skipped_batches = int(state_dict["skipped_batches"])
        skipped_updates = int(state_dict["skipped_updates"])
        if state_dict.get("torch_rng") is not None:
            torch.set_rng_state(state_dict["torch_rng"])
        if (
            torch.cuda.is_available()
            and state_dict.get("cuda_rng") is not None
            and len(state_dict["cuda_rng"]) == torch.cuda.device_count()
        ):
            torch.cuda.set_rng_state_all(state_dict["cuda_rng"])
        if state_dict.get("numpy_rng") is not None:
            np.random.set_state(state_dict["numpy_rng"])
        if state_dict.get("python_rng") is not None:
            random.setstate(state_dict["python_rng"])
        print(f"[v2] Resumed from {resume_ckpt} at global_step={global_step}/{max_steps}")

    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project=config.get("wandb_project", "fyp-selectkd-v2"),
                name=config.get("wandb_run_name", output_dir.name),
                config=config,
                resume="allow",
            )
        except ImportError:
            print("[v2] wandb not installed; continuing with local JSONL logging.")

    history_path = output_dir / "metrics_history.jsonl"
    if resume_ckpt is None and history_path.exists():
        history_path.unlink()

    loss_type = str(config.get("loss_type", "jsd"))
    kd_temp = float(config.get("kd_temperature", 1.0))
    kd_lambda = float(config.get("kd_lambda", 0.5))
    jsd_beta = float(config.get("jsd_beta", 0.5))
    skew_alpha = float(config.get("skew_alpha", 0.2))
    weight_sft = bool(config.get("weight_sft", False))
    grad_clip = float(config.get("grad_clip", 1.0))

    running = {"total_loss": 0.0, "ce_loss": 0.0, "kd_loss": 0.0, "tar": 0.0, "mean_w": 0.0, "count": 0}
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(total=max_steps, initial=global_step, desc=f"train_v2 ({output_dir.name})")

    # Advance sampler permutation for completed epochs when resuming
    num_batches = max(len(dataloader), 1)
    epochs_completed = micro_step // num_batches
    batches_to_skip = micro_step % num_batches
    if resume_ckpt is not None and epochs_completed > 0:
        gen = getattr(getattr(dataloader, "sampler", None), "generator", None)
        if gen is not None:
            n_ds = len(dataloader.dataset)
            for _ in range(epochs_completed):
                torch.randperm(n_ds, generator=gen)
    first_epoch = True

    while global_step < max_steps:
        for b_idx, batch in enumerate(dataloader):
            if first_epoch and b_idx < batches_to_skip:
                continue

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            teacher_topk_logprobs = batch["teacher_topk_logprobs"].to(device, non_blocking=True)
            teacher_topk_indices = batch["teacher_topk_indices"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_autocast):
                outputs = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

            student_logits = outputs.logits.float()

            need_features = log_features or (use_selective and select_mode in ("context_aware", "learned_v2"))
            features = None
            mask_shifted = None
            if need_features:
                features, mask_shifted = extract_shifted_features(
                    student_logits=student_logits,
                    teacher_topk_logprobs=teacher_topk_logprobs,
                    teacher_topk_indices=teacher_topk_indices,
                    input_ids=input_ids,
                    labels=labels,
                    tokenizer=tokenizer,
                )

            if log_features and features is not None and mask_shifted is not None:
                with torch.no_grad():
                    targets_s = labels[:, 1:].clamp(min=0)
                    t_top1 = (teacher_topk_indices[:, :-1, 0] == targets_s).float()
                    t_match = (teacher_topk_indices[:, :-1] == targets_s.unsqueeze(-1))
                    t_probs = teacher_topk_logprobs[:, :-1].float().exp()
                    t_gold_p = (t_probs * t_match.float()).sum(dim=-1)
                    s_probs = torch.softmax(student_logits[:, :-1], dim=-1)
                    s_gold_p = torch.gather(s_probs, dim=-1, index=targets_s.unsqueeze(-1)).squeeze(-1)
                    feature_buffer.append({
                        "features": features.cpu().numpy().astype("float16"),
                        "mask": mask_shifted.cpu().numpy(),
                        "teacher_top1_correct": t_top1.cpu().numpy().astype("float16"),
                        "student_gold_prob": s_gold_p.cpu().numpy().astype("float16"),
                        "teacher_gold_prob": t_gold_p.cpu().numpy().astype("float16"),
                    })
                if len(feature_buffer) >= feature_flush_every:
                    flush_feature_buffer_v2(feature_buffer, feature_dir, feature_shard_idx)
                    feature_buffer = []
                    feature_shard_idx += 1

            weights = None
            tar = 1.0
            mean_w = 1.0
            if use_selective:
                if select_mode == "fixed_v2":
                    weights, tar = select_fixed_v2(
                        student_logits=student_logits,
                        teacher_topk_indices=teacher_topk_indices,
                        labels=labels,
                        k=int(config.get("select_k", 1)),
                        beta=float(config.get("select_beta", 0.25)),
                    )
                    mean_w = float(weights.sum().item() / (labels[:, 1:] != -100).float().sum().clamp(min=1.0).item())
                elif select_mode == "context_aware":
                    weights, sel_stats = select_context_aware(
                        features=features,
                        mask=mask_shifted,
                        teacher_conf_tau=float(config.get("teacher_conf_tau", 0.45)),
                        jsd_boost=float(config.get("jsd_boost", 1.0)),
                        reasoning_boost=float(config.get("reasoning_boost", 0.75)),
                        answer_boost=float(config.get("answer_boost", 0.75)),
                        w_min=float(config.get("w_min", 0.30)),
                        w_max=float(config.get("w_max", 2.00)),
                    )
                    tar = sel_stats["tar"]
                    mean_w = sel_stats["mean_weight"]
                elif select_mode == "learned_v2":
                    weights, sel_stats = select_learned_v2(
                        mlp=mlp,
                        features=features,
                        mask=mask_shifted,
                        w_min=float(config.get("w_min", 0.30)),
                        w_max=float(config.get("w_max", 1.70)),
                    )
                    tar = sel_stats["tar"]
                    mean_w = sel_stats["mean_weight"]
                else:
                    raise ValueError(f"Unknown v2 select_mode: {select_mode}")

            loss, stats = compute_hybrid_kd_loss(
                student_logits=student_logits,
                teacher_topk_logprobs=teacher_topk_logprobs,
                teacher_topk_indices=teacher_topk_indices,
                labels=labels,
                weights=weights,
                temperature=kd_temp,
                loss_type=loss_type,
                kd_lambda=kd_lambda,
                jsd_beta=jsd_beta,
                skew_alpha=skew_alpha,
                weight_sft=weight_sft,
            )

            micro_step += 1
            tokens_seen += int(attention_mask.sum())
            if torch.isfinite(loss):
                scaled_loss = loss / grad_accum
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                running["total_loss"] += stats["total_loss"]
                running["ce_loss"] += stats["ce_loss"]
                running["kd_loss"] += stats["kd_loss"]
                running["tar"] += tar
                running["mean_w"] += mean_w
                running["count"] += 1
            else:
                skipped_batches += 1

            del outputs, loss, student_logits
            if features is not None:
                del features

            if micro_step % grad_accum != 0:
                continue

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
            if torch.isfinite(grad_norm):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
            else:
                skipped_updates += 1
                if use_scaler:
                    scaler.update()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            pbar.update(1)

            if global_step % log_every == 0 or global_step == max_steps:
                elapsed = max(time.time() - t_start, 1e-6)
                cnt = max(running["count"], 1)
                avg_total = running["total_loss"] / cnt
                avg_ce = running["ce_loss"] / cnt
                avg_kd = running["kd_loss"] / cnt
                avg_tar = running["tar"] / cnt
                avg_w = running["mean_w"] / cnt
                lr = scheduler.get_last_lr()[0]
                mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                gn = float(grad_norm) if torch.isfinite(grad_norm) else float("nan")

                print(
                    f"[v2] step {global_step:4d}/{max_steps} | loss {avg_total:.4f} "
                    f"(CE {avg_ce:.4f}, KD {avg_kd:.4f}) | TAR {avg_tar:.3f} | "
                    f"w {avg_w:.2f} | lr {lr:.2e} | gn {gn:.3f} | mem {mem_gb:.1f} GB"
                )
                row_log = {
                    "step": global_step,
                    "total_loss": round(avg_total, 5),
                    "ce_loss": round(avg_ce, 5),
                    "kd_loss": round(avg_kd, 5),
                    "tar": round(avg_tar, 4),
                    "mean_weight": round(avg_w, 4),
                    "lr": lr,
                    "grad_norm": gn,
                    "peak_mem_gb": round(mem_gb, 2),
                    "elapsed_sec": round(elapsed, 1),
                }
                with history_path.open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(row_log) + "\n")

                if wandb_run is not None:
                    wandb_run.log(row_log, step=global_step)

                running = {"total_loss": 0.0, "ce_loss": 0.0, "kd_loss": 0.0, "tar": 0.0, "mean_w": 0.0, "count": 0}

            if save_every > 0 and global_step % save_every == 0 and global_step < max_steps:
                save_full_checkpoint(
                    output_dir / f"step_{global_step}",
                    student, tokenizer, optimizer, scheduler, scaler,
                    {
                        "global_step": global_step,
                        "micro_step": micro_step,
                        "tokens_seen": tokens_seen,
                        "skipped_batches": skipped_batches,
                        "skipped_updates": skipped_updates,
                    },
                    is_final=False,
                )

            if global_step >= max_steps:
                break

        first_epoch = False

    pbar.close()

    if log_features and feature_buffer:
        flush_feature_buffer_v2(feature_buffer, feature_dir, feature_shard_idx)

    save_full_checkpoint(
        final_path,
        student, tokenizer, optimizer, scheduler, scaler,
        {
            "global_step": global_step,
            "micro_step": micro_step,
            "tokens_seen": tokens_seen,
            "skipped_batches": skipped_batches,
            "skipped_updates": skipped_updates,
        },
        is_final=True,
    )

    if wandb_run is not None:
        wandb_run.finish()

    print(f"[v2] Done in {(time.time() - t_start) / 60:.1f} min | skipped {skipped_batches}/{skipped_updates}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved KD training loop (v2).")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--resume", default=None, help="'auto' or path to checkpoint dir.")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train(config, args)


if __name__ == "__main__":
    main()
