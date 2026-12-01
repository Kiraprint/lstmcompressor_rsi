#!/usr/bin/env python3
"""Schematics for the deck: the codec loop and the switching weights.

Both are drawn from measured data:
  * ``figs/pipeline.png`` -- the coding loop itself (architecture);
  * ``figs/switch.png``   -- expert weights recorded during a real encode
    (``/tmp/wlog.json``, written by ``_wlog.py``).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("figs")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "figure.dpi": 200, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})

INK = "#1a3a5c"
NEU = "#2f6f9f"
STAT = "#c0673b"
MIX = "#3f8f5f"
GREY = "#6b7a88"


def box(ax, x, y, w, h, text, face, edge, size=9.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.1, facecolor=face, edgecolor=edge))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=edge, weight=weight, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=GREY, style="-|>", rad=0.0, lw=1.1, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 linewidth=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---------------------------------------------------------------- pipeline ----
fig, ax = plt.subplots(figsize=(9.2, 4.3))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.axis("off")

box(ax, 0.15, 3.55, 1.75, 0.95, "файл\n100 000 Б", "#eef3f8", INK)
box(ax, 2.25, 3.55, 1.95, 0.95, "128 потоков\nпо 625 Б", "#eef3f8", INK)
box(ax, 4.55, 3.55, 2.05, 0.95, "LSTM\n768×1", "#e6f0f7", NEU, weight="bold")
box(ax, 7.0, 3.55, 2.15, 0.95, "$p_{nn}(x_t)$", "#e6f0f7", NEU)

box(ax, 4.55, 1.85, 2.05, 0.95, "order-1…6\n+ LZP", "#fbeee6", STAT, weight="bold")
box(ax, 7.0, 1.85, 2.15, 0.95, "$p_e(x_t)$", "#fbeee6", STAT)

box(ax, 2.15, 2.42, 1.95, 1.00, "байесовское\nпереключение", "#eaf5ee", MIX,
    size=10, weight="bold")
box(ax, 0.15, 2.42, 1.65, 1.00, "арифм.\nкодер", "#eef3f8", INK)
box(ax, 0.15, 1.15, 1.65, 0.85, "биты", "#f2f2f2", GREY)
box(ax, 2.15, 1.15, 1.95, 0.85, "шаг SGD", "#f7f0e6", "#9a6b2f", size=9.5)

arrow(ax, 1.9, 4.02, 2.25, 4.02)
arrow(ax, 4.2, 4.02, 4.55, 4.02)
arrow(ax, 6.6, 4.02, 7.0, 4.02)
arrow(ax, 8.05, 3.55, 8.05, 2.8)
arrow(ax, 6.6, 2.32, 7.0, 2.32)
arrow(ax, 7.0, 3.0, 4.15, 2.95, color=MIX, lw=1.3)
arrow(ax, 2.15, 2.92, 1.8, 2.92, color=MIX, lw=1.3)
arrow(ax, 0.97, 2.42, 0.97, 2.0)
arrow(ax, 3.1, 1.15, 3.1, 0.55, color="#9a6b2f")
arrow(ax, 3.1, 0.55, 5.55, 0.55, color="#9a6b2f")
arrow(ax, 5.55, 0.55, 5.55, 3.55, color="#9a6b2f", rad=-0.25)

ax.text(5.55, 3.16, "$p=\\sum_e w_e p_e$", fontsize=11, color=MIX,
        ha="center", va="center", weight="bold",
        bbox=dict(fc="white", ec="none", pad=1.5))
ax.text(3.1, 0.35, "один шаг на символ, затем следующий байт", fontsize=8.2, color="#9a6b2f",
        ha="center", va="top")
ax.text(8.05, 2.62, "линейно, не логи", fontsize=8.2, color=GREY, ha="center", va="center")
fig.savefig(OUT / "pipeline.png")
plt.close(fig)

# ---------------------------------------------------------------- switching ---
def measure_weights() -> dict:
    """Re-record the expert weights with one real encode pass (no coder)."""
    import math
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).parent))
    from codec import nn as nnm
    from codec.config import Config
    from codec.core import FastExperts, _lr
    from codec.optim import build_optimizer

    cfg = Config.load(Path(__file__).parent / "config.json")
    raw = (Path(__file__).parent / "data" / "enwik5").read_bytes()
    length = len(raw)
    alphabet = sorted(set(raw))
    V = len(alphabet)
    lut = np.zeros(256, dtype=np.int64)
    for i, b in enumerate(alphabet):
        lut[b] = i

    n = min(cfg.n_streams, length)
    slice_len = math.ceil(length / n)
    steps, T = slice_len, cfg.seq_len
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = nnm.build(cfg.arch, V, cfg).to(dev)
    muon = [p for nm, p in model.named_parameters()
            if nm in ("rnn.weight_ih_l0", "rnn.weight_hh_l0")]
    opt = build_optimizer(cfg, model, muon)
    exp = FastExperts(cfg, V, n)

    state = model.init_state(n, dev)
    cursors = [i * slice_len for i in range(n)]
    hists = [bytearray() for _ in range(n)]
    first = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if cursors[i] < length:
            first[i] = lut[raw[cursors[i]]]
            cursors[i] += 1
        hists[i].append(first[i])
    seq = torch.tensor(first, dtype=torch.long, device=dev).view(n, 1).repeat(1, T)

    wl, bpb, bits, coded = [], [], 0.0, 0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = _lr(cfg, step, steps)
        logits, new_state = model(seq, state)
        logp_t = torch.log_softmax(logits, dim=1)
        logp_nn = logp_t.detach().cpu().numpy()
        old_h = [bytes(h) for h in hists]
        old_l = [len(h) for h in hists]
        exp.set_alpha(step, steps)
        p = exp.bayes_probs(logp_nn, old_h, old_l)
        syms = np.zeros(n, dtype=np.int64)
        masks = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if cursors[i] < length:
                k = lut[raw[cursors[i]]]
                masks[i] = 1.0
                cursors[i] += 1
                bits += -math.log2(max(p[i][k], 1e-300))
                coded += 1
            else:
                k = 0
            syms[i] = k
            hists[i].append(k)
        exp.bayes_update(syms)
        exp.update(old_h, syms, old_l)
        sym_t = torch.tensor(syms, dtype=torch.long, device=dev)
        m = torch.tensor(masks, dtype=torch.float32, device=dev)
        sel = logp_t.gather(1, sym_t.view(-1, 1)).view(-1)
        if m.sum() > 0:
            loss = -(sel * m).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
        seq = torch.cat([seq[:, 1:], sym_t.view(n, 1)], dim=1).detach()
        state = model.detach(new_state)
        if step % 16 == 0:
            wl.append([round(float(x), 5) for x in exp.w.mean(axis=0)])
            bpb.append(round(bits / max(1, coded), 5))
    return {"w": wl, "bpb": bpb, "step": 16}


_CACHE = Path("/tmp/wlog.json")
if _CACHE.exists():
    data = json.loads(_CACHE.read_text())
else:
    print("recording expert weights (one encode pass)…")
    data = measure_weights()
    _CACHE.write_text(json.dumps(data))
W = np.array(data["w"])
bpb = np.array(data["bpb"])
step = data["step"]
x = np.arange(len(W)) * step
names = ["сеть", "order-1", "order-2", "order-3", "order-4", "order-6", "LZP"]
colors = [NEU, "#f0c9a8", "#e5a97c", "#d98a55", "#c0673b", "#8f4a26", "#9aa7b3"]

fig, ax = plt.subplots(figsize=(7.4, 3.5))
ax.stackplot(x, W.T, labels=names, colors=colors, edgecolor="white", linewidth=0.4)
ax.set_xlim(x[0], x[-1])
ax.set_ylim(0, 1)
ax.set_xlabel("шаг кодирования (символы, 128 потоков)", fontsize=9)
ax.set_ylabel("вес эксперта $w_e$", fontsize=9)
ax.grid(alpha=0.25, axis="y")
ax.legend(loc="lower center", ncol=7, fontsize=7.6, frameon=False,
          bbox_to_anchor=(0.5, -0.42), handlelength=1.0, columnspacing=0.9)

ax2 = ax.twinx()
ax2.plot(x, bpb, color="black", lw=1.3, ls="--")
ax2.set_ylabel("бит/байт (кодер)", fontsize=9)
ax2.set_ylim(2.2, 7.6)
ax2.tick_params(labelsize=8)
ax.tick_params(labelsize=8)

i64 = int(round(64 / step))
ax.annotate(f"шаг 64: сеть {W[i64, 0]:.2f}", xy=(64, 0.9), xytext=(150, 0.97),
            fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.8, color=INK))
ax.annotate(f"конец: сеть {W[-1, 0]:.2f}", xy=(x[-1] - 12, 0.75), xytext=(650, 0.62),
            fontsize=8, color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.8, color=INK))
fig.savefig(OUT / "switch.png")
plt.close(fig)

print("schematics -> figs/pipeline.png, figs/switch.png")
