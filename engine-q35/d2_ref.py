#!/usr/bin/env python3
"""d2_ref.py DUMP_DIR DRAFTER.gguf [GGUF_PY_DIR]: the DFlash 2 drafter's block in numpy, after llama.cpp's graphs (src/models/dflash.cpp
build_layers, dflash2.cpp build_dflash2_conv), against what the engine dumped with FNX_DFLASH2_DUMP (card 0): every stage of
every layer computed here from the engine's own values of the stage before, so the first stage that differs is the one at
fault; then the whole block from its inputs (the embedding rows and the rings), and the last window's rows of the rings from
its fc sums. Checks the engine's kernels, not the reading of the model both share."""
import os
import sys
import numpy as np
if len(sys.argv) > 3:   # llama.cpp's gguf-py, when it is not installed
    sys.path.insert(0, sys.argv[3])
from gguf import GGUFReader
from gguf.quants import dequantize

D, G = sys.argv[1], sys.argv[2]
N, HD, H, KVH, FF, L, RING, WIN, BLK, NG = 2048, 128, 16, 2, 6144, 5, 2560, 2048, 8, 128
meta = dict(l.split() for l in open(f"{D}/meta.txt"))
P, lo, win_pos, win_T = int(meta["P"]), int(meta["lo"]), int(meta["win_pos"]), int(meta["win_T"])
r = GGUFReader(G)
base = float(r.fields["dflash.rope.freq_base"].contents())
eps = float(r.fields["dflash.attention.layer_norm_rms_epsilon"].contents())
T = {t.name: t for t in r.tensors}
_w = {}


def W(name):   # [rows][cols] float64
    if name not in _w:
        t = T[name]
        _w[name] = dequantize(t.data, t.tensor_type).astype(np.float64).reshape([int(x) for x in reversed(t.shape)])
    return _w[name]


def rms(x, w):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def rope(x, pos):   # x [T][heads][128], NeoX pairs (i, i + 64)
    j = np.arange(64)
    th = np.asarray(pos, dtype=np.float64)[:, None, None] * (base ** (-2.0 * j / HD))[None, None, :]
    c, s = np.cos(th), np.sin(th)
    a, b = x[..., :64], x[..., 64:]
    return np.concatenate([a * c - b * s, a * s + b * c], -1)


def conv(y, dyn, b, side):   # y [R][N]; dyn [R][2 sides][2 taps][N / 16]; b [2 sides][2 taps][N]
    d = dyn.reshape(-1, 2, 2, NG)[:, side]            # [R][2][NG]
    w = np.repeat(d, 16, axis=-1) + b[side][None]     # [R][2][N]
    out = w[:, 0] * y
    out[1:] += w[1:, 1] * y[:-1]
    return out


def attend(q, kblk, vblk, il):   # q [R][H][HD] roped; block K / V [R][KVH][HD]; the context from the rings
    ao = np.zeros((BLK, H, HD))
    for t in range(BLK):
        idx = np.arange(max(P - (WIN - 1) + t, lo, 0), P) % RING
        for h in range(H):
            g = h // (H // KVH)
            K = np.concatenate([kc[il, idx, g], kblk[: t + 1, g]])
            V = np.concatenate([vc[il, idx, g], vblk[: t + 1, g]])
            s = K @ q[t, h] / np.sqrt(HD)
            pr = np.exp(s - s.max())
            ao[t, h] = (pr / pr.sum()) @ V
    return ao.reshape(BLK, N)


def cmpr(name, eng, ref, quiet=False):
    a, b = eng.astype(np.float64).reshape(len(ref), -1), ref.reshape(len(ref), -1)
    cos = [float((a[i] * b[i]).sum() / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-30)) for i in range(len(a))]
    rel = float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))
    bad = min(cos) < 0.9999
    if not quiet or bad:
        print(f"{'** ' if bad else '   '}{name}: max |diff| / max |value| {rel:.2e}; cosine per row min {min(cos):.6f}" + (f"  rows: {' '.join(f'{c:.4f}' for c in cos)}" if bad else ""))
    return bad


def dump(il, name, shape):
    f = f"{D}/L{il}.{name}.bin"
    return np.fromfile(f, np.float32).astype(np.float64).reshape(shape) if os.path.exists(f) else None


emb = np.fromfile(f"{D}/emb.bin", np.float32).reshape(2, N).astype(np.float64)
kc = np.fromfile(f"{D}/kc.bin", np.float16).reshape(L, RING, KVH, HD).astype(np.float64)
vc = np.fromfile(f"{D}/vc.bin", np.float16).reshape(L, RING, KVH, HD).astype(np.float64)
x_eng = np.fromfile(f"{D}/x.bin", np.float32).reshape(BLK, N)
hid_eng = np.fromfile(f"{D}/hid.bin", np.float32).reshape(BLK - 1, N)
x0 = np.concatenate([emb[:1], np.repeat(emb[1:], BLK - 1, 0)])
pos = P + np.arange(BLK)
bidx = pos % RING
print(f"block at position {P}, the ring from {lo}")
# ---- stage by stage, each from the engine's own values of the stage before
if dump(0, "xn", (BLK, N)) is not None:
    nbad = 0
    xp = x0
    for il in range(L):
        p = f"blk.{il}."
        e = {n: dump(il, n, s) for n, s in (("xn", (BLK, N)), ("dyn", (BLK, 4 * NG)), ("c", (BLK, N)), ("qkv", (BLK, N + 512)), ("qrope", (BLK, N + 512)),
                                              ("ao", (BLK, N)), ("o", (BLK, N)), ("xa", (BLK, N)), ("c2", (BLK, N)), ("gu", (BLK, 2 * FF)), ("h", (BLK, FF)),
                                              ("o2", (BLK, N)), ("x", (BLK, N)))}
        ab, mb = W(p + "attn_conv_base").reshape(2, 2, N), W(p + "ffn_conv_base").reshape(2, 2, N)
        nbad += cmpr(f"layer {il} xn    (rms, attn_norm)", e["xn"], rms(xp, W(p + "attn_norm.weight")), True)
        nbad += cmpr(f"layer {il} dyn   (attn_conv_proj)", e["dyn"], e["xn"] @ W(p + "attn_conv_proj.weight").T, True)
        nbad += cmpr(f"layer {il} c     (conv in)", e["c"], conv(e["xn"], e["dyn"], ab, 0), True)
        wqkv = np.concatenate([W(p + "attn_q.weight"), W(p + "attn_k.weight"), W(p + "attn_v.weight")])
        nbad += cmpr(f"layer {il} qkv   (attn_q | k | v)", e["qkv"], e["c"] @ wqkv.T, True)
        q = rope(rms(e["qkv"][:, :N].reshape(BLK, H, HD), W(p + "attn_q_norm.weight")), pos)
        nbad += cmpr(f"layer {il} q     (head norm, rope)", e["qrope"][:, :N], q.reshape(BLK, N), True)
        k = rope(rms(e["qkv"][:, N:N + 256].reshape(BLK, KVH, HD), W(p + "attn_k_norm.weight")), pos)
        nbad += cmpr(f"layer {il} K     (the block's rows in the ring)", kc[il, bidx].reshape(BLK, -1), k.reshape(BLK, -1), True)
        nbad += cmpr(f"layer {il} V     (the block's rows in the ring)", vc[il, bidx].reshape(BLK, -1), e["qkv"][:, N + 256:], True)
        nbad += cmpr(f"layer {il} ao    (attention)", e["ao"], attend(e["qrope"][:, :N].reshape(BLK, H, HD), kc[il, bidx], vc[il, bidx], il), True)
        nbad += cmpr(f"layer {il} o     (attn_output)", e["o"], e["ao"] @ W(p + "attn_output.weight").T, True)
        nbad += cmpr(f"layer {il} xa    (+ conv out)", e["xa"], xp + conv(e["o"], e["dyn"], ab, 1), True)
        xn2 = rms(e["xa"], W(p + "ffn_norm.weight"))
        dyn2 = xn2 @ W(p + "ffn_conv_proj.weight").T
        nbad += cmpr(f"layer {il} c2    (ffn_norm, ffn_conv_proj, conv in)", e["c2"], conv(xn2, dyn2, mb, 0), True)
        wgu = np.concatenate([W(p + "ffn_gate.weight"), W(p + "ffn_up.weight")])
        nbad += cmpr(f"layer {il} gu    (ffn_gate | up)", e["gu"], e["c2"] @ wgu.T, True)
        g = e["gu"][:, :FF]
        with np.errstate(over="ignore"):
            nbad += cmpr(f"layer {il} h     (silu(gate) up)", e["h"], g / (1.0 + np.exp(-g)) * e["gu"][:, FF:], True)
        nbad += cmpr(f"layer {il} o2    (ffn_down)", e["o2"], e["h"] @ W(p + "ffn_down.weight").T, True)
        nbad += cmpr(f"layer {il} x     (+ conv out)", e["x"], e["xa"] + conv(e["o2"], dyn2, mb, 1), True)
        xp = e["x"]
    print(f"stage by stage: {nbad} of {L * 16} stages differ" + ("" if nbad else " (every stage follows from the one before it)"))
# ---- the whole block from its inputs
x = x0.copy()
for il in range(L):
    p = f"blk.{il}."
    ab, mb = W(p + "attn_conv_base").reshape(2, 2, N), W(p + "ffn_conv_base").reshape(2, 2, N)
    xn = rms(x, W(p + "attn_norm.weight"))
    dyn = xn @ W(p + "attn_conv_proj.weight").T
    c = conv(xn, dyn, ab, 0)
    q = rope(rms((c @ W(p + "attn_q.weight").T).reshape(BLK, H, HD), W(p + "attn_q_norm.weight")), pos)
    k = rope(rms((c @ W(p + "attn_k.weight").T).reshape(BLK, KVH, HD), W(p + "attn_k_norm.weight")), pos)
    v = (c @ W(p + "attn_v.weight").T).reshape(BLK, KVH, HD)
    x = x + conv(attend(q, k, v, il) @ W(p + "attn_output.weight").T, dyn, ab, 1)
    xn = rms(x, W(p + "ffn_norm.weight"))
    dyn = xn @ W(p + "ffn_conv_proj.weight").T
    c = conv(xn, dyn, mb, 0)
    gt = c @ W(p + "ffn_gate.weight").T
    with np.errstate(over="ignore"):
        hh = gt / (1.0 + np.exp(-gt)) * (c @ W(p + "ffn_up.weight").T)
    x = x + conv(hh @ W(p + "ffn_down.weight").T, dyn, mb, 1)
hid = rms(x[1:], W("output_norm.weight"))
cmpr("the whole block: residual after the layers", x_eng, x)
cmpr("the whole block: hidden rows after the output norm", hid_eng, hid)
# ---- the last window's rows in the rings, from its fc sums
if win_pos >= 0 and win_T > 0:
    n = min(win_T, max(0, P - win_pos))   # rows the block did not write over
    if n > 0:
        cx = np.fromfile(f"{D}/cx.bin", np.float32).reshape(-1, N)[:n].astype(np.float64)
        xin = rms(cx, W("enc.output_norm.weight"))
        for il in (0, L - 1):
            p = f"blk.{il}."
            k = rope(rms((xin @ W(p + "attn_k.weight").T).reshape(n, KVH, HD), W(p + "attn_k_norm.weight")), win_pos + np.arange(n))
            v = (xin @ W(p + "attn_v.weight").T).reshape(n, KVH, HD)
            idx = (win_pos + np.arange(n)) % RING
            cmpr(f"layer {il}: the window's {n} K rows in the ring", kc[il, idx].reshape(n, -1), k.reshape(n, -1))
            cmpr(f"layer {il}: the window's {n} V rows in the ring", vc[il, idx].reshape(n, -1), v.reshape(n, -1))
