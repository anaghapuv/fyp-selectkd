import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"

print("=" * 60)
print("[smoke] Checking GPU")
print("=" * 60)
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

print("\n[smoke] Loading tokenizer")
tok = AutoTokenizer.from_pretrained(STUDENT, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print(f"Vocab size: {tok.vocab_size}")

print("\n[smoke] Loading student")
student = AutoModelForCausalLM.from_pretrained(
    STUDENT,
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
print(f"Student params: {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M")

print("\n[smoke] Student forward pass")
prompt = "What is 2 + 2? Answer step by step."
inputs = tok(prompt, return_tensors="pt").to(student.device)
with torch.no_grad():
    out = student(**inputs)
print(f"Logits shape: {out.logits.shape}")

print("\n[smoke] Loading teacher")
teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER,
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
teacher.eval()
print(f"Teacher params: {sum(p.numel() for p in teacher.parameters()) / 1e6:.1f}M")

print("\n[smoke] Teacher forward pass + top-50")
with torch.no_grad():
    t_out = teacher(**inputs)
t_logits = t_out.logits[0, -1, :]
t_logprobs = torch.log_softmax(t_logits, dim=-1)
topk = torch.topk(t_logprobs, k=50)
print(f"Top-50 shape: {topk.values.shape}")
print(f"Top-5 tokens: {[tok.decode(i) for i in topk.indices[:5]]}")

print("\n[smoke] Testing KD loss")
from src.train import vanilla_kd_loss
B, T, V, K = 2, 32, tok.vocab_size, 50
student_logits = torch.randn(B, T, V, device=student.device) * 0.1
teacher_topk_logprobs = torch.randn(B, T, K, device=student.device) - 3.0
teacher_topk_indices = torch.randint(0, V, (B, T, K), device=student.device)
labels = torch.randint(0, V, (B, T), device=student.device)
labels[:, :8] = -100

for lt in ["forward_kl", "reverse_kl", "hard_ce"]:
    loss = vanilla_kd_loss(student_logits, teacher_topk_logprobs, teacher_topk_indices,
                           labels, loss_type=lt)
    print(f"  {lt}: {loss.item():.4f}")

print("\n[smoke] ALL CHECKS PASSED")