"""Hybrid probe: mix the online LSTM's bit probabilities with a bit-level CM.

Both sides are evaluated at the same position, so the mixture is exactly what a
real (legal) hybrid would see.  Sweeps lambda to find the achievable ceiling.
"""
import math, sys
import numpy as np
from collections import defaultdict

raw = open("data/enwik5", "rb").read()
N = len(raw)
alpha = np.load("/tmp/lut_alphabet.npy").tolist()
lut = {b: i for i, b in enumerate(alpha)}
V = len(alpha)
P = np.load("/tmp/P_lstm.npy").astype(np.float64)      # [N, V] LSTM probs
ids = np.array([lut[b] for b in raw])

# LSTM CONDITIONAL bit probabilities: p(bit j = 1 | bits 7..j+1 already coded)
AV = np.array(alpha)                      # symbol id -> byte value
BITS = ((AV[:, None] >> np.arange(7, -1, -1)[None, :]) & 1).astype(np.int64)  # [V,8]
def cond_bits(i, partial):
    """Return p(bit=1 | partial) for the 8 bit positions of position i."""
    pref = bin(partial)[3:] if partial > 1 else ""     # bits already emitted
    depth = len(pref)
    # mask of symbols whose leading `depth` bits equal the partial prefix
    if depth:
        m = np.ones(V, dtype=bool)
        for d, ch in enumerate(pref):
            m &= (BITS[:, d] == int(ch))
    else:
        m = np.ones(V, dtype=bool)
    row = P[i] * m
    tot = row.sum()
    if tot <= 0:
        return np.full(8, 0.5)
    row = row / tot
    out = np.zeros(8)
    for j in range(depth, 8):
        sel = m & (BITS[:, j] == 1)
        out[j] = row[sel].sum()
    return out

def stretch(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))

def squash(x):
    if x > 30: return 1 - 1e-13
    if x < -30: return 1e-13
    return 1.0 / (1.0 + math.exp(-x))

def run_cm(lam):
    models = [defaultdict(lambda: [1, 1]) for _ in range(7)]
    W = [0.0] * (7 * 256)
    LR_MIX, bits = 0.002, 0.0
    for i in range(N):
        byte = raw[i]
        partial = 1
        cb = cond_bits(i, 1)
        for j, bp in enumerate(range(7, -1, -1)):
            bit = (byte >> bp) & 1
            hist = raw[max(0, i - 8):i]
            keys = [(partial,)] + [(k, hist[-k:], partial) for k in (1, 2, 3, 4, 6)]
            w0 = i
            while w0 > 0 and i - w0 < 16 and (65 <= raw[w0-1] <= 90 or 97 <= raw[w0-1] <= 122):
                w0 -= 1
            keys.append(("w", raw[w0:i][-12:], partial))
            ps = []
            for m, key in enumerate(keys):
                a, b = models[m][key]
                ps.append(a / (a + b))
            z = sum(W[m * 256 + (partial & 255)] * stretch(ps[m]) for m in range(7))
            p_cm = squash(z)
            p_l = cb[j]
            p = (1 - lam) * p_l + lam * p_cm          # linear mix of bit probs
            p = min(max(p, 1e-9), 1 - 1e-9)
            bits -= math.log2(p if bit else 1 - p)
            g = (bit - p) * LR_MIX
            for m in range(7):
                W[m * 256 + (partial & 255)] += g * stretch(ps[m])
            for m, key in enumerate(keys):
                c = models[m][key]
                c[bit] += 1
                if c[0] + c[1] > 1024:
                    c[0] = (c[0] + 1) // 2; c[1] = (c[1] + 1) // 2
            partial = (partial << 1) | bit
            if partial < 256:
                cb = cond_bits(i, partial)
    return bits

for lam in (0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 1.0):
    b = run_cm(lam)
    print(f"lambda={lam:<5} {b/8:8.0f} B  bpb {b/N:.4f}  ratio {N/(b/8):.3f}", flush=True)
