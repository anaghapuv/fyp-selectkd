"""
data.py -- STUB version for A to develop against.
S will replace this with the real cached-logit loader by Sept 23.
"""
import torch
from torch.utils.data import Dataset
import numpy as np


class FakeLogitDataset(Dataset):
    """Generates realistic-looking teacher logits. For dev only."""
    def __init__(self, num_samples=256, seq_len=512, vocab_size=151936, top_k=50, seed=42):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.top_k = top_k

        g = torch.Generator().manual_seed(seed)

        self.input_ids = torch.randint(0, vocab_size, (num_samples, seq_len), generator=g, dtype=torch.long)
        self.attention_mask = torch.ones_like(self.input_ids)
        self.labels = self.input_ids.clone()
        self.labels[:, :seq_len // 4] = -100

        self.teacher_topk_indices = torch.randint(
            0, vocab_size, (num_samples, seq_len, top_k), generator=g, dtype=torch.long
        )

        base = -torch.arange(top_k).float() * 0.5
        noise = torch.randn(num_samples, seq_len, top_k, generator=g) * 0.1
        self.teacher_topk_logprobs = base + noise - 3.0

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
            "teacher_topk_logprobs": self.teacher_topk_logprobs[idx],
            "teacher_topk_indices": self.teacher_topk_indices[idx],
        }


def build_dataloader(config, tokenizer=None):
    from torch.utils.data import DataLoader
    ds = FakeLogitDataset(num_samples=256, seq_len=config["max_seq_len"])
    return DataLoader(ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)