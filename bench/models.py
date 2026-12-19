"""PyTorch reference models for the benchmark workloads.

The same architectures are built by the Rust engine (src/builder.rs).  Parameter
names and layouts are kept identical so weights exported by `fpt-export` can be
loaded here for bit-level cross checking.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> workload description.  Shared with the Rust side (src/configs.rs).
CONFIGS = {
    # overhead-dominated regime (tiny GEMMs, PyTorch dispatch dominates)
    "mlp_tiny": dict(kind="mlp", B=1, D=64, L=4),
    "mlp_small": dict(kind="mlp", B=8, D=256, L=4),
    # transformer blocks: GPT-2 style pre-LN, causal self attention
    "blk_tiny": dict(kind="block", B=1, S=16, D=128, H=4),
    "blk_small": dict(kind="block", B=1, S=64, D=256, H=4),
    "blk_med": dict(kind="block", B=4, S=128, D=512, H=8),
    "blk_large": dict(kind="block", B=8, S=256, D=1024, H=16),
}


class Mlp(nn.Module):
    def __init__(self, D, L):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(D, D) for _ in range(L)])

    def forward(self, x):
        for lin in self.layers:
            x = F.gelu(lin(x), approximate="tanh")
        return x


class Block(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.D, self.H = D, H
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        self.fc1 = nn.Linear(D, 4 * D)
        self.fc2 = nn.Linear(4 * D, D)

    def forward(self, x):
        B, S, D = x.shape
        H = self.H
        Dh = D // H
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q = q.view(B, S, H, Dh).transpose(1, 2)
        k = k.view(B, S, H, Dh).transpose(1, 2)
        v = v.view(B, S, H, Dh).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, S, D)
        x = x + self.proj(a)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


def build(name):
    c = CONFIGS[name]
    if c["kind"] == "mlp":
        model = Mlp(c["D"], c["L"])
        x_shape = (c["B"], c["D"])
    else:
        model = Block(c["D"], c["H"])
        x_shape = (c["B"], c["S"], c["D"])
    return model, x_shape


def flops(name):
    """Forward FLOPs (2*MAC) of the matmul/attention work, used for roofline."""
    c = CONFIGS[name]
    if c["kind"] == "mlp":
        return 2 * c["B"] * c["D"] * c["D"] * c["L"]
    B, S, D = c["B"], c["S"], c["D"]
    T = B * S
    lin = 2 * T * D * (3 * D + D + 4 * D + 4 * D)
    # causal attention: QK^T and PV each ~ S*(S+1)/2 * Dh MACs per head
    attn = 2 * 2 * B * (S * (S + 1) // 2) * D
    return lin + attn


def param_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def load_export(path):
    """Parse the binary tensor container written by `fpt-export`."""
    import struct
    import numpy as np

    out = {}
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    (n,) = struct.unpack_from("<I", data, off)
    off += 4
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + ln].decode()
        off += ln
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from("<" + "Q" * nd, data, off)
        off += 8 * nd
        cnt = 1
        for d in dims:
            cnt *= d
        arr = np.frombuffer(data, dtype="<f4", count=cnt, offset=off).reshape(dims)
        off += 4 * cnt
        out[name] = torch.from_numpy(arr.copy())
    return out
