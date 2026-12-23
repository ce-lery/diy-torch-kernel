"""Measure the GPU memory (torch.cuda.memory_allocated) at each phase of a training step,
for the GPT2 model of perf_gpt2.py (pytorch / torch_custom).

The model, the data and the optimizer are the same as perf_gpt2.py.
With --release, y_pred and loss are deleted at the end of each iteration.
Without it, they are kept until the next iteration like perf_gpt2.py.

Usage:
    uv run python bench_memory.py --condition=torch
    uv run python bench_memory.py --condition=custom
    uv run python bench_memory.py --condition=custom --release
"""
import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.append("../../src/build")
sys.path.append("../../")

MiB = 1024**2


def build(condition):
    if condition == "custom":
        from torch_custom.gpt import GPT2Config, GPT2
        from torch_custom.optim import AdamW
        from torch_custom.nn import cross_entropy

        config = GPT2Config(max_len=256, seed=42, vocab_size=32000, num_blocks=6, hidden_size=512,
                            attn_pdrop=0.1, embed_pdrop=0.1, resid_pdrop=0.1, num_heads=8)
        model = GPT2(config).to(torch.float32).to("cuda")
        # same parameters as perf_gpt2.py
        params = [model.embedding.token_embeddings.weight,
                  model.ln.weight, model.ln.bias, model.ln.alpha,
                  model.lm_head.weight]
        for b in model.decoder:
            params.extend([b.ln1.weight, b.ln1.bias, b.ln1.alpha,
                           b.attn.attn.c_attn.weight, b.attn.attn.c_attn.bias,
                           b.attn.c_proj.weight, b.attn.c_proj.bias,
                           b.ln2.weight, b.ln2.bias, b.ln2.alpha,
                           b.feed_forward.c_fc.weight, b.feed_forward.c_fc.bias,
                           b.feed_forward.c_proj.weight, b.feed_forward.c_proj.bias])
        optimizer = AdamW(params, lr=1e-4, weight_decay=0.1)
        loss_fn = lambda y_pred, y: cross_entropy(y_pred.flatten(0, 1), y.flatten().to(torch.int32))
    else:
        from tests.python.gpt2_fp32 import GPT2Answer, GPT2ConfigAnswer

        config = GPT2ConfigAnswer(max_len=256, seed=42, vocab_size=32000, num_blocks=6, hidden_size=512,
                                  attn_pdrop=0.1, embed_pdrop=0.1, resid_pdrop=0.1, num_heads=8)
        model = GPT2Answer(config).to(torch.float32).to("cuda")
        params = list(model.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1)
        loss_fn = lambda y_pred, y: F.cross_entropy(y_pred.flatten(0, 1), y.flatten())
    return model, params, optimizer, loss_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="custom", choices=["torch", "custom"])
    parser.add_argument("--release", action="store_true", help="delete y_pred and loss at the end of each iteration")
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(42)
    X = torch.randint(0, 32000, (8, 256)).to("cuda")
    y = torch.randint(0, 32000, (8, 256)).to("cuda")

    model, params, optimizer, loss_fn = build(args.condition)
    # a tied parameter (lm_head.weight and token_embeddings.weight) is counted once
    params = list({id(p): p for p in params}.values())
    numel = sum(p.numel() for p in params)
    print(f"parameters: {len(params)} tensors, {numel / 1e6:.1f} M elements, {numel * 4 / MiB:.1f} MiB")

    def allocated():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / MiB

    for it in range(args.iters):
        torch.cuda.reset_peak_memory_stats()
        start = allocated()
        optimizer.zero_grad()
        y_pred = model(X.to(torch.int32))
        after_forward = allocated()
        loss = loss_fn(y_pred, y)
        after_loss = allocated()
        loss.backward()
        after_backward = allocated()
        optimizer.step()
        after_step = allocated()
        print(f"iter {it}: start {start:7.1f} | forward {after_forward:7.1f} | loss {after_loss:7.1f} | "
              f"backward {after_backward:7.1f} | step {after_step:7.1f} | peak {torch.cuda.max_memory_allocated() / MiB:7.1f} [MiB]")
        if args.release:
            del y_pred, loss


if __name__ == "__main__":
    main()
