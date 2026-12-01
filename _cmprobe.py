"""Ceiling probe: bit-level context mixing (lpaq-lite) on enwik5.

Not the deliverable -- only measures what a properly built statistical model
achieves on 100 kB, to know whether a hybrid has any headroom at all.
"""
import math, sys
from collections import defaultdict

raw = open(sys.argv[1] if len(sys.argv) > 1 else "data/enwik5", "rb").read()
N = len(raw)

class Ctx:
    """Bit-level counter: context -> (n0, n1)."""
    __slots__ = ("c",)
    def __init__(self):
        self.c = defaultdict(lambda: [0, 0])

def stretch(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))

def squash(x):
    if x > 30: return 1 - 1e-13
    if x < -30: return 1e-13
    return 1.0 / (1.0 + math.exp(-x))

# models: context key -> counts, plus a logistic mixer over their predictions
models = [defaultdict(lambda: [1, 1]) for _ in range(7)]
W = [0.0] * (7 * 256)          # mixer weights per (bit-position, model) bucket
LR_MIX = 0.002
LR_P = 0.35                     # counter adaptation

def ctx_keys(i, bitpos, partial):
    hist = raw[max(0, i - 8):i]
    keys = []
    keys.append((partial,))                                    # order-0 (partial byte)
    for k in (1, 2, 3, 4, 6):
        keys.append((k, hist[-k:], partial))
    # word model
    j = i
    while j > 0 and i - j < 16 and (65 <= raw[j-1] <= 90 or 97 <= raw[j-1] <= 122):
        j -= 1
    keys.append(("w", raw[j:i][-12:], partial))
    return keys

bits = 0.0
for i in range(N):
    byte = raw[i]
    partial = 1
    for bp in range(7, -1, -1):
        bit = (byte >> bp) & 1
        keys = ctx_keys(i, bp, partial)
        ps, ws = [], []
        for m, key in enumerate(keys):
            a, b = models[m][key]
            p = a / (a + b)
            ps.append(p)
            ws.append(W[m * 256 + (partial & 255)])
        z = sum(w * stretch(p) for w, p in zip(ws, ps))
        p = squash(z)
        p = min(max(p, 1e-9), 1 - 1e-9)
        bits -= math.log2(p if bit else 1 - p)
        # mixer update
        g = (bit - p) * LR_MIX
        for m, (p_m, key) in enumerate(zip(ps, keys)):
            idx = m * 256 + (partial & 255)
            W[idx] += g * stretch(p_m)
        # counter update
        for m, key in enumerate(keys):
            c = models[m][key]
            c[bit] += 1
            if c[0] + c[1] > 1024:
                c[0] = (c[0] + 1) // 2
                c[1] = (c[1] + 1) // 2
        partial = (partial << 1) | bit

print(f"{N} B -> {bits/8:.0f} B, bpb {bits/N:.4f}, ratio {N/(bits/8):.3f}")
