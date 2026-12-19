"""Training throughput of the fpt-train small model in PyTorch (same architecture,
batch and optimiser), for comparison with `fpt-train train`.

    .venv/bin/python bench/train_torch.py [--mode tf32|bf16] [--steps 60]

Llama-style decoder: RMSNorm, RoPE (interleaved pairs), GQA, SwiGLU, tied
embedding; AdamW with global-norm clipping.  Random tokens (throughput only).
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="tf32", choices=["tf32", "bf16"])
p.add_argument("--steps", type=int, default=60)
p.add_argument("--warmup", type=int, default=15)
p.add_argument("--compile", action="store_true")
a = p.parse_args()

V, D, L, H, KV, HD, FF, S, B = 8192, 512, 8, 8, 4, 64, 1536, 256, 16
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def rope_tables():
    inv = 10000.0 ** (-torch.arange(0, HD, 2, device=dev).float() / HD)
    ang = torch.arange(S, device=dev).float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


COS, SIN = rope_tables()


def rope(x):  # x: B, h, S, HD (pairs 2i, 2i+1)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    y0 = x0 * COS - x1 * SIN
    y1 = x0 * SIN + x1 * COS
    return torch.stack((y0, y1), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.an = nn.RMSNorm(D, eps=1e-5)
        self.fn = nn.RMSNorm(D, eps=1e-5)
        self.wq = nn.Linear(D, H * HD, bias=False)
        self.wk = nn.Linear(D, KV * HD, bias=False)
        self.wv = nn.Linear(D, KV * HD, bias=False)
        self.wo = nn.Linear(H * HD, D, bias=False)
        self.wgu = nn.Linear(D, 2 * FF, bias=False)
        self.wdn = nn.Linear(FF, D, bias=False)

    def forward(self, x):
        h = self.an(x)
        q = self.wq(h).view(B, S, H, HD).transpose(1, 2)
        k = self.wk(h).view(B, S, KV, HD).transpose(1, 2)
        v = self.wv(h).view(B, S, KV, HD).transpose(1, 2)
        q, k = rope(q), rope(k)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.wo(o.transpose(1, 2).reshape(B, S, H * HD))
        g, u = self.wgu(self.fn(x)).chunk(2, -1)
        return x + self.wdn(F.silu(g) * u)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.norm = nn.RMSNorm(D, eps=1e-5)

    def forward(self, ids, tgt):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        lg = self.norm(x) @ self.emb.weight.t()
        return F.cross_entropy(lg.float().view(-1, V), tgt.view(-1))


m = Model().to(dev)
n = sum(p.numel() for p in m.parameters())
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
step_fn = m
if a.compile:
    step_fn = torch.compile(m)


def step():
    ids = torch.randint(0, V, (B, S), device=dev)
    tgt = torch.randint(0, V, (B, S), device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.mode == "bf16"):
        loss = step_fn(ids, tgt)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()


for _ in range(a.warmup):
    step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
for _ in range(a.steps):
    step()
torch.cuda.synchronize()
el = time.perf_counter() - t0
print(
    f"torch {torch.__version__} {a.mode}{' compile' if a.compile else ''}: {n} params, batch {B} x {S}, "
    f"{a.steps * B * S / el:.0f} tok/s ({el / a.steps * 1e3:.1f} ms/step), peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
)
