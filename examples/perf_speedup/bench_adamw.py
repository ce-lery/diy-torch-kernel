"""Compare the time of optimizer.step() between torch.optim.AdamW and torch_custom AdamW.

The parameters are those of the GPT2 model used in perf_gpt2.py, and random gradients are set to them.

Usage:
    uv run python bench_adamw.py
"""
import sys
import time

import torch

sys.path.append("../../src/build")
sys.path.append("../../")
from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer
from torch_custom.optim import AdamW


def bench(optimizer, name, warmup=3, iters=20):
    for _ in range(warmup):
        optimizer.step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        optimizer.step()
    torch.cuda.synchronize()
    print(f"{name:<40}: {(time.perf_counter() - start) / iters * 1e3:.2f} ms/step")


def main():
    config = GPT2ConfigAnswer(max_len=256, seed=42, vocab_size=32000, num_blocks=6, hidden_size=512,
                              attn_pdrop=0.1, embed_pdrop=0.1, resid_pdrop=0.1, num_heads=8)
    model = GPT2Answer(config).to(torch.float32).to("cuda")
    params = list(model.parameters())
    print(f"parameters: {len(params)} tensors, {sum(p.numel() for p in params) / 1e6:.1f} M elements")
    for p in params:
        p.grad = torch.randn_like(p)

    bench(torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1), "torch.optim.AdamW (default, foreach)")
    bench(torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1, fused=True), "torch.optim.AdamW(fused=True)")
    bench(torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1, foreach=False), "torch.optim.AdamW(foreach=False)")
    bench(AdamW(params, lr=1e-4, weight_decay=0.1), "torch_custom AdamW")


if __name__ == "__main__":
    main()
