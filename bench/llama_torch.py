"""PyTorch baselines for Llama 3 GGUF (Q4_0) inference on the GPU.

Two variants over the same weights (read from the GGUF with bench/llama_ref.py):

  int4  : weights converted to PyTorch's int4 tinygemm layout
          (aten._weight_int4pack_mm, group size 32, bf16 scales): the optimised
          PyTorch path used by gpt-fast.  bf16 activations, eager mode.
  naive : weights kept as Q4_0 (uint8 nibbles + fp16 scales) and dequantised to
          fp16 by torch ops right before each matmul (cuBLAS).  The straightforward
          way to run a 4-bit checkpoint in PyTorch.

Both: fp32 residual stream, RMSNorm/RoPE/SwiGLU in torch ops, static fp16/bf16 KV
cache, F.scaled_dot_product_attention (GQA), exact fp16 output layer, greedy argmax.
The prompt is processed in one shot (single causal SDPA call), then one token per
step.
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llama_ref import Gguf, config, rope_inv_freq  # noqa: E402


def q4_0_tensors(g, name, dev):
    """(nibbles uint8 [N, K] in element order, scales fp32 [N, K/32]) of a Q4_0 tensor."""
    b, dims, ty = g.raw(name)
    assert ty == 2, f"{name}: expected Q4_0, got type {ty}"
    K, N = dims[0], dims[1]
    u8 = torch.frombuffer(bytearray(b), dtype=torch.uint8).to(dev).reshape(N, K // 32, 18)
    d = u8[:, :, :2].contiguous().view(torch.float16).reshape(N, K // 32).float()
    qs = u8[:, :, 2:]
    q = torch.cat([qs & 15, qs >> 4], dim=2).reshape(N, K)  # element j | j+16 per block
    return q, d


class Linear4:
    def __init__(self, q, d, mode):
        self.mode = mode
        self.n, self.k = q.shape
        if mode == "int4":
            packed = (q[:, 0::2] << 4 | q[:, 1::2]).contiguous()
            self.w = torch.ops.aten._convert_weight_to_int4pack(packed, 8)
            self.sz = torch.stack([d.T, torch.zeros_like(d.T)], dim=-1).to(torch.bfloat16).contiguous()
        else:
            # Q4_0 storage: two nibbles per byte (element 2i low, 2i+1 high) + fp16 scales
            self.qs = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
            self.d = d.to(torch.float16)
        del q

    def __call__(self, x):
        if self.mode == "int4":
            return torch.ops.aten._weight_int4pack_mm(x.to(torch.bfloat16).contiguous(), self.w, 32, self.sz)
        lo = (self.qs & 15).to(torch.float16)
        hi = (self.qs >> 4).to(torch.float16)
        w = torch.stack([lo, hi], dim=2).reshape(self.n, self.k) - 8.0
        w = (w.reshape(self.n, self.k // 32, 32) * self.d[:, :, None]).reshape(self.n, self.k)
        return x.to(torch.float16) @ w.T


class TorchLlama:
    def __init__(self, path, mode="int4", max_ctx=4096, dev="cuda"):
        t0 = time.time()
        self.mode, self.dev, self.max_ctx = mode, dev, max_ctx
        g = Gguf(path)
        self.c = c = config(g)
        self.inv = rope_inv_freq(g, c, dev)
        self.adt = torch.bfloat16 if mode == "int4" else torch.float16
        self.layers = []
        for layer in range(c["L"]):
            def lin(names):
                qs, ds = zip(*[q4_0_tensors(g, f"blk.{layer}.{n}.weight", dev) for n in names])
                return Linear4(torch.cat(qs), torch.cat(ds), mode)

            L = dict(qkv=lin(["attn_q", "attn_k", "attn_v"]), wo=lin(["attn_output"]),
                     gu=lin(["ffn_gate", "ffn_up"]), dn=lin(["ffn_down"]),
                     na=g.weight(f"blk.{layer}.attn_norm.weight", dev), nf=g.weight(f"blk.{layer}.ffn_norm.weight", dev))
            self.layers.append(L)
            torch.cuda.empty_cache()
        self.norm = g.weight("output_norm.weight", dev)
        b, dims, ty = g.raw("output.weight")
        assert ty == 1
        self.out = torch.frombuffer(bytearray(b), dtype=torch.float16).reshape(dims[1], dims[0]).to(dev)
        b, dims, ty = g.raw("token_embd.weight")
        assert ty == 1
        self.emb = torch.frombuffer(bytearray(b), dtype=torch.float16).reshape(dims[1], dims[0]).pin_memory()
        del b
        nkv, hd = c["nkv"], c["hd"]
        self.kc = torch.zeros(c["L"], 1, nkv, max_ctx, hd, dtype=self.adt, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.load_s = time.time() - t0

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.c["eps"]) * w

    def rope(self, x, pos):
        ang = pos[:, None].float() * self.inv[None, :]
        cs, sn = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack([a * cs - b * sn, a * sn + b * cs], dim=-1).flatten(-2)

    @torch.no_grad()
    def forward(self, toks, p0):
        """toks: list of token ids at positions p0..; returns argmax of the last."""
        c = self.c
        T = len(toks)
        nh, nkv, hd = c["nh"], c["nkv"], c["hd"]
        pos = torch.arange(p0, p0 + T, device=self.dev)
        x = self.emb[torch.tensor(toks)].to(self.dev, non_blocking=True).float()
        for li, L in enumerate(self.layers):
            h = self.rms(x, L["na"])
            qkv = L["qkv"](h).float()
            q = qkv[:, : nh * hd].view(T, nh, hd)
            k = qkv[:, nh * hd: (nh + nkv) * hd].view(T, nkv, hd)
            v = qkv[:, (nh + nkv) * hd:].view(T, nkv, hd)
            q, k = self.rope(q, pos), self.rope(k, pos)
            self.kc[li, 0, :, p0:p0 + T] = k.transpose(0, 1).to(self.adt)
            self.vc[li, 0, :, p0:p0 + T] = v.transpose(0, 1).to(self.adt)
            kk = self.kc[li, :, :, : p0 + T]
            vv = self.vc[li, :, :, : p0 + T]
            qq = q.transpose(0, 1)[None].to(self.adt)
            if p0 == 0:
                o = F.scaled_dot_product_attention(qq, kk, vv, is_causal=T > 1, enable_gqa=True)
            elif T == 1:
                o = F.scaled_dot_product_attention(qq, kk, vv, enable_gqa=True)
            else:
                mask = torch.ones(T, p0 + T, dtype=torch.bool, device=self.dev).tril(p0)
                o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, enable_gqa=True)
            o = o[0].transpose(0, 1).reshape(T, nh * hd)
            x = x + L["wo"](o).float()
            h = self.rms(x, L["nf"])
            gu = L["gu"](h).float()
            ff = gu.shape[1] // 2
            x = x + L["dn"](F.silu(gu[:, :ff]) * gu[:, ff:]).float()
        h = self.rms(x[-1:], self.norm).to(torch.float16)
        return int((h @ self.out.T).argmax(-1).item())

    def generate(self, prompt, max_new, deadline=None):
        """Greedy: returns (tokens, ttft_s, decode_s, decode_steps)."""
        t0 = time.time()
        tok = self.forward(prompt, 0)
        torch.cuda.synchronize()
        ttft = time.time() - t0
        out = [tok]
        t1 = time.time()
        p = len(prompt)
        while len(out) < max_new and p + 1 < self.max_ctx:
            if deadline is not None and time.time() >= deadline:
                break
            tok = self.forward([tok], p)
            p += 1
            out.append(tok)
        torch.cuda.synchronize()
        return out, ttft, time.time() - t1, len(out) - 1


if __name__ == "__main__":
    # python bench/llama_torch.py <gguf> <int4|naive> <ids-file> [max_new]
    path, mode, ids_path = sys.argv[1], sys.argv[2], sys.argv[3]
    max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    ids = [int(t) for t in open(ids_path).read().replace(",", " ").split()]
    m = TorchLlama(path, mode, max_ctx=len(ids) + max_new + 8)
    print(f"loaded in {m.load_s:.1f} s, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB", file=sys.stderr)
    out, ttft, dec, steps = m.generate(ids, max_new)
    print(" ".join(map(str, out)))
    print(f"prompt {len(ids)} tok: TTFT {ttft * 1e3:.1f} ms ({len(ids) / ttft:.0f} tok/s); "
          f"decode {steps} steps {dec * 1e3:.1f} ms ({steps / max(dec, 1e-9):.2f} tok/s)", file=sys.stderr)
