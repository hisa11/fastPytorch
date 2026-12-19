"""Independent PyTorch reference for Llama 3 GGUF models (validation of fpt-llm).

Reads the GGUF directly (no llama.cpp / transformers), dequantises every weight to
fp32 and runs the full causal forward over a token sequence on the GPU, one layer's
weights at a time.  Writes the logits of every position as raw f32 [n][vocab].

  python bench/llama_ref.py <model.gguf> <ids-file> <out.bin>

Also used as the PyTorch baseline engine (``LlamaTorch``) by bench/llama_bench.py.
"""
import struct
import sys

import torch

GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 8: ("Q8_0", 32, 34), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}


class Gguf:
    def __init__(self, path):
        self.path = path
        f = open(path, "rb")
        self.f = f
        assert f.read(4) == b"GGUF"
        (ver,) = struct.unpack("<I", f.read(4))
        n_t, n_kv = struct.unpack("<QQ", f.read(16))
        self.kv = {}
        for _ in range(n_kv):
            k = self._str()
            (ty,) = struct.unpack("<I", f.read(4))
            self.kv[k] = self._val(ty)
        self.tensors = {}
        for _ in range(n_t):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (dims, ty, off)
        align = self.kv.get("general.alignment", 32)
        pos = f.tell()
        self.data = (pos + align - 1) // align * align

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", "replace")

    def _val(self, ty):
        f = self.f
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if ty in fmt:
            return struct.unpack("<" + fmt[ty], f.read(struct.calcsize(fmt[ty])))[0]
        if ty == 8:
            return self._str()
        if ty == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            return [self._val(et) for _ in range(n)]
        raise ValueError(ty)

    def raw(self, name):
        dims, ty, off = self.tensors[name]
        _, be, bb = GGML[ty]
        numel = 1
        for d in dims:
            numel *= d
        self.f.seek(self.data + off)
        return self.f.read(numel // be * bb), dims, ty

    def weight(self, name, dev="cuda"):
        """fp32 tensor in PyTorch orientation: shape reversed (rows, K)."""
        b, dims, ty = self.raw(name)
        shape = tuple(reversed(dims))
        u8 = torch.frombuffer(bytearray(b), dtype=torch.uint8).to(dev)
        kind = GGML[ty][0]
        if kind == "F32":
            return u8.view(torch.float32).reshape(shape)
        if kind == "F16":
            return u8.view(torch.float16).float().reshape(shape)
        if kind == "BF16":
            return u8.view(torch.bfloat16).float().reshape(shape)
        if kind == "Q4_0":
            blk = u8.reshape(-1, 18)
            d = blk[:, :2].contiguous().view(torch.float16).float()
            qs = blk[:, 2:]
            q = torch.cat([qs & 15, qs >> 4], dim=1).float() - 8.0
            return (q * d).reshape(shape)
        if kind == "Q4_1":
            blk = u8.reshape(-1, 20)
            d = blk[:, :2].contiguous().view(torch.float16).float()
            m = blk[:, 2:4].contiguous().view(torch.float16).float()
            qs = blk[:, 4:]
            q = torch.cat([qs & 15, qs >> 4], dim=1).float()
            return (q * d + m).reshape(shape)
        if kind == "Q8_0":
            blk = u8.reshape(-1, 34)
            d = blk[:, :2].contiguous().view(torch.float16).float()
            q = blk[:, 2:].contiguous().view(torch.int8).float()
            return (q * d).reshape(shape)
        if kind == "Q6_K":
            blk = u8.reshape(-1, 210)
            ql, qh, sc = blk[:, :128], blk[:, 128:192], blk[:, 192:208].contiguous().view(torch.int8).float()
            d = blk[:, 208:210].contiguous().view(torch.float16).float()
            out = torch.empty(blk.shape[0], 256, device=dev)
            for half in range(2):
                l_ = ql[:, half * 64:(half + 1) * 64]
                h_ = qh[:, half * 32:(half + 1) * 32]
                s_ = sc[:, half * 8:(half + 1) * 8]
                q1 = ((l_[:, :32] & 15) | ((h_ & 3) << 4)).float() - 32
                q2 = ((l_[:, 32:] & 15) | (((h_ >> 2) & 3) << 4)).float() - 32
                q3 = ((l_[:, :32] >> 4) | (((h_ >> 4) & 3) << 4)).float() - 32
                q4 = ((l_[:, 32:] >> 4) | (((h_ >> 6) & 3) << 4)).float() - 32
                for qi, (q, so) in enumerate([(q1, 0), (q2, 2), (q3, 4), (q4, 6)]):
                    scale = torch.cat([s_[:, so:so + 1].expand(-1, 16), s_[:, so + 1:so + 2].expand(-1, 16)], dim=1)
                    out[:, half * 128 + qi * 32: half * 128 + qi * 32 + 32] = d * scale * q
            return out.reshape(shape)
        raise ValueError(kind)


def config(g):
    k = lambda s, d=None: g.kv.get("llama." + s, d)  # noqa: E731
    d = k("embedding_length")
    nh = k("attention.head_count")
    c = dict(L=k("block_count"), d=d, nh=nh, nkv=k("attention.head_count_kv", nh), ffn=k("feed_forward_length"),
             eps=k("attention.layer_norm_rms_epsilon", 1e-5), base=k("rope.freq_base", 10000.0))
    c["hd"] = k("attention.key_length", d // nh)
    return c


def rope_inv_freq(g, c, dev):
    hd = c["hd"]
    inv = torch.tensor([c["base"] ** (-2.0 * i / hd) for i in range(hd // 2)], dtype=torch.float64)
    if "rope_freqs.weight" in g.tensors:
        inv = inv / g.weight("rope_freqs.weight", "cpu").double()
    return inv.float().to(dev)


def rope(x, pos, inv):
    """x [T, H, hd], adjacent-pair rotation (GGUF / llama.cpp NORM layout)."""
    ang = pos[:, None].float() * inv[None, :]  # [T, hd/2]
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * c - b * s
    out[..., 1::2] = a * s + b * c
    return out


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@torch.no_grad()
def reference_logits(path, ids, dev="cuda"):
    g = Gguf(path)
    c = config(g)
    inv = rope_inv_freq(g, c, dev)
    T = len(ids)
    pos = torch.arange(T, device=dev)
    eb, edims, ety = g.raw("token_embd.weight")
    _, ebe, ebb = GGML[ety]
    erow = edims[0] // ebe * ebb
    x = torch.cat([_dequant_bytes(eb[t * erow:(t + 1) * erow], ety, (1, edims[0]), dev) for t in ids])
    del eb
    nh, nkv, hd = c["nh"], c["nkv"], c["hd"]
    mask = torch.full((T, T), float("-inf"), device=dev).triu(1)
    for layer in range(c["L"]):
        W = lambda n: g.weight(f"blk.{layer}.{n}.weight", dev)  # noqa: E731
        h = rms(x, W("attn_norm"), c["eps"])
        q = (h @ W("attn_q").T).view(T, nh, hd)
        k = (h @ W("attn_k").T).view(T, nkv, hd)
        v = (h @ W("attn_v").T).view(T, nkv, hd)
        q, k = rope(q, pos, inv), rope(k, pos, inv)
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        att = torch.einsum("thd,shd->hts", q, k) / hd ** 0.5 + mask
        o = torch.einsum("hts,shd->thd", att.softmax(-1), v).reshape(T, nh * hd)
        x = x + o @ W("attn_output").T
        h = rms(x, W("ffn_norm"), c["eps"])
        gt, up = h @ W("ffn_gate").T, h @ W("ffn_up").T
        x = x + (torch.nn.functional.silu(gt) * up) @ W("ffn_down").T
    h = rms(x, g.weight("output_norm.weight", dev), c["eps"])
    name = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    # output layer in row chunks (fp32 copy of 128k x 4096 is 2 GB)
    b, dims, ty = g.raw(name)
    logits = []
    vocab = dims[1]
    rows_per = 16384
    _, be, bb = GGML[ty]
    row_bytes = dims[0] // be * bb
    for r0 in range(0, vocab, rows_per):
        r1 = min(vocab, r0 + rows_per)
        w = _dequant_bytes(b[r0 * row_bytes:r1 * row_bytes], ty, (r1 - r0, dims[0]), dev)
        logits.append(h @ w.T)
    return torch.cat(logits, dim=1)


def _dequant_bytes(b, ty, shape, dev):
    class _G(Gguf):
        def __init__(self):
            pass

        def raw(self, name):
            return b, tuple(reversed(shape)), ty

    return _G().weight("x", dev)


def main():
    path, ids_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = [int(t) for t in open(ids_path).read().replace(",", " ").split()]
    lg = reference_logits(path, ids)
    with open(out, "wb") as f:
        f.write(lg.float().cpu().contiguous().numpy().tobytes())
    print(f"wrote {lg.shape[0]} x {lg.shape[1]} logits", file=sys.stderr)


if __name__ == "__main__":
    main()
