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
data = json.loads(Path("/tmp/wlog.json").read_text())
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
