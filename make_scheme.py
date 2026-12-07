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
        snap = ([round(float(x), 5) for x in exp.w.mean(axis=0)]
                if step % 16 == 0 else None)   # weights that coded this step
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
        if snap is not None:
            wl.append(snap)
            bpb.append(round(bits / max(1, coded), 5))
    return {"w": wl, "bpb": bpb, "step": 16, "orders": list(cfg.orders),
            "E": exp.E, "n_streams": n}


_CACHE = Path("/tmp/wlog.json")
if _CACHE.exists():
    data = json.loads(_CACHE.read_text())
else:
    print("recording expert weights (one encode pass)…")
    data = measure_weights()
    _CACHE.write_text(json.dumps(data))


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


# -------------------------------------------------------------- structure ----
fig, ax = plt.subplots(figsize=(5.6, 4.8))
ax.set_xlim(0, 5.6)
ax.set_ylim(0, 4.8)
ax.axis("off")

box(ax, 0.20, 4.05, 1.55, 0.50, "файл\n100 000 Б", "#eef3f8", INK, size=9)
box(ax, 3.05, 4.05, 2.35, 0.50, "256 непрерывных кусков\nпо 391 Б", "#eef3f8", INK, size=9)
arrow(ax, 1.78, 4.30, 3.03, 4.30)

box(ax, 0.20, 3.02, 2.30, 0.60, "LSTM, hidden 768\nобщие веса", "#e6f0f7", NEU,
    size=9.2, weight="bold")
box(ax, 3.05, 3.02, 2.35, 0.60, "n-граммы 1–6, 8\nобщие таблицы", "#fbeee6", STAT,
    size=9.2, weight="bold")
arrow(ax, 4.22, 4.05, 4.22, 3.64)

box(ax, 0.20, 2.02, 5.20, 0.62,
    "переключение:   $p = \\sum_e w_e\\,p_e$   — свой $\\mathbf{w}$ у каждого потока",
    "#eaf5ee", MIX, size=9.0, weight="bold")
arrow(ax, 1.35, 3.02, 1.35, 2.66)
arrow(ax, 4.22, 3.02, 4.22, 2.66)

box(ax, 1.55, 1.22, 2.50, 0.48, "арифметический кодер", "#eef3f8", INK, size=9)
arrow(ax, 2.80, 2.02, 2.80, 1.72)

box(ax, 1.55, 0.52, 2.50, 0.44, "биты", "#f2f2f2", GREY, size=9)
arrow(ax, 2.80, 1.22, 2.80, 0.98)

ax.plot([4.05, 5.45, 5.45], [0.74, 0.74, 3.32], color="#9a6b2f", lw=1.0)
arrow(ax, 5.45, 3.32, 5.28, 3.32, color="#9a6b2f", lw=1.0)
ax.text(2.80, 0.22, "после каждого символа: шаг SGD, обновление счётчиков, постериор $w$",
        fontsize=7.5, color="#9a6b2f", ha="center", va="center")
fig.savefig(OUT / "structure.png")
plt.close(fig)

# ------------------------------------------------------------------- batch ----
fig, ax = plt.subplots(figsize=(4.6, 4.3))
ax.set_xlim(0, 4.6)
ax.set_ylim(0, 4.3)
ax.axis("off")

x0, x1, y0, y1 = 1.35, 3.95, 1.05, 3.40
nrow, ncol = 9, 7
ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="white",
                           edgecolor="0.55", lw=0.8, zorder=1))
for i in range(1, nrow):
    y = y0 + i * (y1 - y0) / nrow
    ax.plot([x0, x1], [y, y], color="0.82", lw=0.6, zorder=2)
for j in range(1, ncol):
    x = x0 + j * (x1 - x0) / ncol
    ax.plot([x, x], [y0, y1], color="0.82", lw=0.6, zorder=2)

cw = (x1 - x0) / ncol
ax.add_patch(plt.Rectangle((x0, y0), cw, y1 - y0, facecolor="#eaf5ee",
                           edgecolor=MIX, lw=1.0, zorder=3))
ax.text(0.98, (y0 + y1) / 2, "256 потоков", rotation=90, fontsize=8.6,
        color=INK, ha="center", va="center")
ax.text((x0 + x1) / 2, 0.78, "391 шаг", fontsize=8.6, color=INK, ha="center", va="center")
ax.annotate("", xy=((x0 + x1) / 2, y1 + 0.06), xytext=((x0 + x1) / 2, y1 + 0.44),
            arrowprops=dict(arrowstyle="-|>", lw=1.1, color=NEU))
ax.text((x0 + x1) / 2, 3.86, "один батч-форвард на столбец", fontsize=8.2,
        color=NEU, ha="center", va="center")
ax.text((x0 + x1) / 2, 0.40, "после столбца — шаг SGD, счётчики и постериор $w$",
        fontsize=7.5, color="#9a6b2f", ha="center", va="center")
fig.savefig(OUT / "batch.png")
plt.close(fig)

W = np.array(data["w"])
bpb = np.array(data["bpb"])
step = data["step"]
x = np.arange(len(W)) * step
names = ["сеть"] + [f"order-{k}" for k in data["orders"]]
colors = [NEU] + ["#" + c for c in ("f0c9a8", "e5a97c", "d98a55", "c0673b",
                                   "8f4a26", "9aa7b3", "7c8794", "6a7280")][:len(names) - 1]

fig = plt.figure(figsize=(8.4, 3.1))
gs = fig.add_gridspec(1, 2, width_ratios=[3.5, 1.0], wspace=0.06)
ax = fig.add_subplot(gs[0, 0])
lax = fig.add_subplot(gs[0, 1])
lax.axis("off")

ax.stackplot(x, W.T, colors=colors, edgecolor="white", linewidth=0.4)
ax.set_xlim(x[0], x[-1])
ax.set_ylim(0, 1)
ax.set_xlabel(f"шаг кодирования ({data.get('n_streams', 256)} потоков)", fontsize=9)
ax.set_ylabel("вес $w_e$", fontsize=9)
ax.grid(alpha=0.25, axis="y")
ax.tick_params(labelsize=9)

xmax_f = float(x[-1])
ax.annotate(f"старт: {W[0, 0]:.3f} у всех", xy=(0, W[0, 0] * 0.94),
            xytext=(0.10 * xmax_f, 0.93), fontsize=8.2, color=INK,
            arrowprops=dict(arrowstyle="->", lw=0.9, color=INK))
ax.annotate(f"шаг 16: {W[1, 0]:.2f}", xy=(16, W[1, 0]), xytext=(0.30 * xmax_f, 0.42),
            fontsize=8.2, color="white",
            arrowprops=dict(arrowstyle="->", lw=0.9, color="white"))

# legend column: experts sorted by their weight at the end of the file
final_w = W[-1]
order = sorted(range(len(names)), key=lambda i: -final_w[i])
lax.text(0.06, 1.02, "вес в конце", fontsize=8.4, color=GREY, va="bottom")
top, dy = 0.92, 0.108
for rank, i in enumerate(order):
    y = top - rank * dy
    lax.add_patch(plt.Rectangle((0.06, y - 0.035), 0.10, 0.055,
                                facecolor=colors[i], edgecolor="none",
                                transform=lax.transAxes, clip_on=False))
    bold = "bold" if i == 0 else "normal"
    lax.text(0.22, y - 0.008, names[i], fontsize=8.8, color=INK if i == 0 else "0.25",
             va="center", transform=lax.transAxes, weight=bold)
    lax.text(0.99, y - 0.008, f"{final_w[i]:.3f}", fontsize=8.8, color=INK,
             va="center", ha="right", transform=lax.transAxes, weight=bold)

fig.savefig(OUT / "switch.png")
plt.close(fig)

print("schematics -> figs/structure.png, figs/batch.png, figs/switch.png")
