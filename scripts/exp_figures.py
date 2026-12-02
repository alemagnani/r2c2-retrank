#!/usr/bin/env python3
"""Figures for the model x topic-set experiment (reads data/experiments/synth_models/analysis.json).

fig_refusal_tradeoff.pdf: for each model, every confidence rule in the grid as a point
(accuracy, HMR), on the synthetic and the official topics. Refusing raises HMR and lowers accuracy;
refusing every topic (accuracy 0) scores 0.974.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
A = json.load(open(BASE / "data/experiments/synth_models/analysis.json"))
OUT = BASE / "docs/figures"
SYN, OFF, INK, MUTED = "#2a78d6", "#eb6834", "#14213D", "#6b6b6b"
NAMES = {"haiku": "Haiku 4.5", "sonnet": "Sonnet 4.6", "opus": "Opus 4.7"}
RAW = "tau0_refNone_cap11.0_cap01.0"
ALL = "tau1.01_refNone_cap11.0_cap01.0"
OURS = "tau0_ref0_cap11.0_cap01.0"  # submitted AC-2 rule: refuse when the verifier disagrees

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8ccd4", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True)
for ax, (m, r) in zip(axes, A["models"].items()):
    g = r["grid"]
    ax.grid(color="#eceef1", lw=0.6)
    ax.set_axisbelow(True)
    ax.scatter([v["acc_synthetic"] for v in g.values()], [v["synthetic"] for v in g.values()],
               s=26, marker="o", color=SYN, edgecolor="white", lw=0.8, label="synthetic (246)", zorder=3)
    ax.scatter([v["acc_official"] for v in g.values()], [v["official"] for v in g.values()],
               s=34, marker="^", color=OFF, edgecolor="white", lw=0.8, label="official (64)", zorder=3)
    for set_ in ("synthetic", "official"):     # ring the rule that answers everything
        ax.scatter([g[RAW]["acc_" + set_]], [g[RAW][set_]], s=90, facecolor="none", edgecolor=INK, lw=1.2, zorder=4)
    x, y = g[RAW]["acc_official"], g[RAW]["official"]
    ax.annotate("raw self-confidence", (x, y), xytext=(x - 0.45, y - 0.06), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    x, y = g[OURS]["acc_official"], g[OURS]["official"]
    ax.scatter([x], [y], s=110, marker="s", facecolor="none", edgecolor=INK, lw=1.4, zorder=4)
    ax.annotate("our rule\n(refuse on\ndisagreement)", (x, y), xytext=(x - 0.55, y - 0.36), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("refuse\neverything", (0, g[ALL]["official"]), xytext=(0.06, 0.62), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_title(NAMES[m], color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel("accuracy")
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0.25, 1.0)
axes[0].set_ylabel("HMR")
axes[1].legend(loc="lower left", frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig_refusal_tradeoff.pdf")
print("wrote", OUT / "fig_refusal_tradeoff.pdf")
