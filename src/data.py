"""
data.py -- Data pipeline for selective KD (owner: S).

Three things live here so every script agrees on them:
  1. The prompt format (tokenize_example). Eval (N) must use the SAME prompt.
  2. CachedLogitDataset: reads the teacher top-k cache written by cache_teacher.py.
  3. build_dataloader(config, tokenizer): what train.py calls.

Per-sample dict (the LOCKED interface from the README), T = sequence length:
  input_ids             [T]     LongTensor
  attention_mask        [T]     LongTensor
  labels                [T]     LongTensor, -100 on prompt and padding
  teacher_topk_logprobs [T, K]  FloatTensor  (K = 50)
  teacher_topk_indices  [T, K]  LongTensor
Extra (non-breaking, for the selector later):
  teacher_entropy       [T]     FloatTensor, entropy of the FULL teacher distribution

ALIGNMENT CONTRACT (important):
  labels follow the Hugging Face convention: labels[t] == input_ids[t] on answer
  tokens. Teacher entries at position t are the teacher's distribution for the
  NEXT token (t+1), exactly like model logits at position t. So the KD loss must
  compare position t with mask labels[t+1] != -100, i.e. shift by one:
      logits[:, :-1], teacher[:, :-1], mask = labels[:, 1:] != -100
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# DataLoader workers fork after the tokenizer has been used; avoid the deadlock warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# 1. Prompt format -- single source of truth. Share with N for eval.
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = (
    "{question}\n"
    "Solve the problem step by step, then give the final answer on the last line "
    "in the form '#### <number>'."
)


def build_messages(question):
    return [{"role": "user", "content": PROMPT_TEMPLATE.format(question=question.strip())}]


def tokenize_example(tokenizer, question, answer, max_seq_len):
    """Chat-format one (question, answer) pair.

    Prompt and answer are tokenized separately and concatenated, so the
    prompt/answer boundary is exact (no guessing from string offsets).
    Returns None if the prompt alone leaves no room for any answer tokens.
    """
    prompt_text = tokenizer.apply_chat_template(
        build_messages(question), tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    # For Qwen2.5-Instruct, eos_token is <|im_end|>, which closes the assistant turn.
    answer_ids = tokenizer(answer.strip() + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

    if len(prompt_ids) >= max_seq_len - 1:
        return None
    input_ids = (prompt_ids + answer_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_seq_len]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "truncated": len(prompt_ids) + len(answer_ids) > max_seq_len,
    }


# ---------------------------------------------------------------------------
# 2. Cached teacher logits
# ---------------------------------------------------------------------------
CACHE_FILES = {
    "input_ids": "input_ids.npy",          # int32 [N_tok]
    "labels": "labels.npy",                # int32 [N_tok]
    "topk_logprobs": "topk_logprobs.npy",  # float16 [N_tok, K]
    "topk_indices": "topk_indices.npy",    # int32 [N_tok, K]
    "entropy": "entropy.npy",              # float16 [N_tok]
}


class CachedLogitDataset(Dataset):
    """Variable-length samples stored back to back in flat memory-mapped arrays.

    offsets[i]:offsets[i+1] is the token range of sample i. Arrays are opened
    lazily so each DataLoader worker gets its own memmap handle.
    """

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No teacher cache at {self.cache_dir}. Run: python src/cache_teacher.py --config <config>"
            )
        self.meta = json.loads(meta_path.read_text())
        if not self.meta.get("complete", False):
            raise RuntimeError(
                f"Teacher cache at {self.cache_dir} is incomplete "
                f"({self.meta.get('batches_done')}/{self.meta.get('num_batches')} batches). "
                "Re-run cache_teacher.py; it resumes where it stopped."
            )
        self.offsets = np.load(self.cache_dir / "offsets.npy")
        self._arrays = None

    def _open(self):
        if self._arrays is None:
            self._arrays = {
                k: np.load(self.cache_dir / f, mmap_mode="r") for k, f in CACHE_FILES.items()
            }
        return self._arrays

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, idx):
        a = self._open()
        s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
        input_ids = torch.from_numpy(np.array(a["input_ids"][s:e], dtype=np.int64))
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.from_numpy(np.array(a["labels"][s:e], dtype=np.int64)),
            "teacher_topk_logprobs": torch.from_numpy(np.array(a["topk_logprobs"][s:e], dtype=np.float32)),
            "teacher_topk_indices": torch.from_numpy(np.array(a["topk_indices"][s:e], dtype=np.int64)),
            "teacher_entropy": torch.from_numpy(np.array(a["entropy"][s:e], dtype=np.float32)),
        }


def make_collate_fn(pad_token_id):
    """Right-pad a list of samples to the longest one in the batch."""
    pad_values = {
        "input_ids": pad_token_id,
        "attention_mask": 0,
        "labels": -100,
        "teacher_topk_logprobs": 0.0,  # masked out by labels; 0 keeps softmax finite
        "teacher_topk_indices": 0,
        "teacher_entropy": 0.0,
    }

    def collate(samples):
        L = max(s["input_ids"].shape[0] for s in samples)
        batch = {}
        for key in samples[0]:
            padded = []
            for s in samples:
                x = s[key]
                pad_len = L - x.shape[0]
                if pad_len > 0:
                    pad_shape = (pad_len,) + tuple(x.shape[1:])
                    x = torch.cat([x, torch.full(pad_shape, pad_values.get(key, 0), dtype=x.dtype)])
                padded.append(x)
            batch[key] = torch.stack(padded)
        return batch

    return collate


# ---------------------------------------------------------------------------
# Dev-only fake data (kept so A can still develop without the cache)
# ---------------------------------------------------------------------------
class FakeLogitDataset(Dataset):
    """Generates realistic-looking teacher logits. For dev only."""

    def __init__(self, num_samples=256, seq_len=512, vocab_size=151936, top_k=50, seed=42):
        g = torch.Generator().manual_seed(seed)
        self.num_samples = num_samples
        self.input_ids = torch.randint(0, vocab_size, (num_samples, seq_len), generator=g)
        self.labels = self.input_ids.clone()
        self.labels[:, : seq_len // 4] = -100
        self.teacher_topk_indices = torch.randint(0, vocab_size, (num_samples, seq_len, top_k), generator=g)
        base = -torch.arange(top_k).float() * 0.5
        noise = torch.randn(num_samples, seq_len, top_k, generator=g) * 0.1
        self.teacher_topk_logprobs = base + noise - 3.0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": torch.ones_like(self.input_ids[idx]),
            "labels": self.labels[idx],
            "teacher_topk_logprobs": self.teacher_topk_logprobs[idx],
            "teacher_topk_indices": self.teacher_topk_indices[idx],
        }


# ---------------------------------------------------------------------------
# 3. Entry point used by train.py
# ---------------------------------------------------------------------------
def build_dataloader(config, tokenizer=None):
    if config.get("use_fake_data", False):
        ds = FakeLogitDataset(num_samples=256, seq_len=config["max_seq_len"])
        return DataLoader(ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)

    ds = CachedLogitDataset(config["cache_dir"])
    meta = ds.meta

    # Refuse to train on a cache built for a different setup.
    if meta["teacher_model"] != config["teacher_model"]:
        raise ValueError(f"Cache teacher {meta['teacher_model']} != config teacher {config['teacher_model']}")
    if meta["max_seq_len"] > config["max_seq_len"]:
        raise ValueError(f"Cache max_seq_len {meta['max_seq_len']} > config max_seq_len {config['max_seq_len']}")

    pad_id = tokenizer.pad_token_id if tokenizer is not None else meta["pad_token_id"]
    g = torch.Generator().manual_seed(config.get("seed", 42))
    return DataLoader(
        ds,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=g,
        num_workers=config.get("num_workers", 2),
        collate_fn=make_collate_fn(pad_id),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.get("num_workers", 2) > 0,
    )