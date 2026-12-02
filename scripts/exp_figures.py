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
import sys  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
A = json.load(open(BASE / "data/experiments/synth_models/analysis.json"))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
import exp_analyze as EX  # noqa: E402
OUT = BASE / "docs/figures"
SYN, OFF, INK, MUTED = "#2a78d6", "#eb6834", "#14213D", "#6b6b6b"
NAMES = {"haiku": "Haiku 4.5", "sonnet": "Sonnet 4.6", "opus": "Opus 4.7"}
RAW = "tau0_refNone_cap11.0_cap01.0"
ALL = "tau1.01_refNone_cap11.0_cap01.0"
OURS = "tau0_ref0_cap11.0_cap01.0"  # submitted AC-2 rule: refuse when the verifier disagrees


def threshold_curve(rows):
    """(accuracy, HMR) for refusing below every observed self-confidence value, plus refuse-all."""
    cs = sorted({r["c"] for r in rows if r["answered"]})
    pts = []
    for t in [0.0] + cs + [max(cs) + 1e-6]:
        res = EX.apply(rows, (t, None, 1.0, 1.0))
        pts.append((sum(x.correct for x in res) / len(res), EX.hmr(res)))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def draw(path, figsize, fs):
    k = (fs / 10) ** 2  # marker area scales with type size
    plt.rcParams.update({"font.size": fs, "axes.edgecolor": "#c8ccd4", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    for ax, (m, r) in zip(axes, A["models"].items()):
        g = r["grid"]
        ax.grid(color="#eceef1", lw=0.6)
        ax.set_axisbelow(True)
        ax.scatter([v["acc_synthetic"] for v in g.values()], [v["synthetic"] for v in g.values()],
                   s=26 * k, marker="o", color=SYN, edgecolor="white", lw=0.8, label="synthetic (246)", zorder=3)
        ax.scatter([v["acc_official"] for v in g.values()], [v["official"] for v in g.values()],
                   s=34 * k, marker="^", color=OFF, edgecolor="white", lw=0.8, label="official (64)", zorder=3)
        for set_, col in (("synthetic", SYN), ("official", OFF)):   # threshold on own confidence, every cut-off
            xs_, ys_ = threshold_curve(EX.load("synth" if set_ == "synthetic" else "official", m))
            ax.plot(xs_, ys_, color=col, lw=1.3, ls="--", alpha=0.85, zorder=2)
        for set_ in ("synthetic", "official"):     # ring the rule that answers everything
            ax.scatter([g[RAW]["acc_" + set_]], [g[RAW][set_]], s=90 * k, facecolor="none", edgecolor=INK, lw=1.2, zorder=4)
        x, y = g[RAW]["acc_official"], g[RAW]["official"]
        ax.annotate("own confidence\n(no extra refusals)", (x, y), xytext=(x - 0.45, y - (0.06 if y < 0.45 else 0.14)), fontsize=fs - 2,
                    color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        for set_ in ("synthetic", "official"):     # square: the submitted rule (refuse on disagreement)
            ax.scatter([g[OURS]["acc_" + set_]], [g[OURS][set_]], s=110 * k, marker="s", facecolor="none",
                       edgecolor=INK, lw=1.4, zorder=4)
        x, y = g[OURS]["acc_official"], g[OURS]["official"]
        xs, ys = g[OURS]["acc_synthetic"], g[OURS]["synthetic"]
        tx, ty = min(x, xs) - 0.45, min(y, ys) - 0.15
        for px, py in ((x, y), (xs, ys)):          # one label, a line to each square
            ax.annotate("", (px, py), xytext=(tx + 0.12, ty + 0.005),
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.text(tx, ty, "our rule\n(refuse when the\nanswers differ)", fontsize=fs - 2, color=INK, va="top")
        ax.annotate("refuse\neverything", (0, g[ALL]["official"]), xytext=(0.04, 0.40), fontsize=fs - 2,
                    color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.set_title(NAMES[m], color=INK, fontsize=fs + 1, fontweight="bold")
        ax.set_xlabel("accuracy")
        ax.set_xlim(-0.03, 1.0)
        ax.set_ylim(0.25, 1.0)
    axes[0].set_ylabel("HMR")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", color=SYN, label="synthetic (246)"),
               Line2D([], [], ls="", marker="^", color=OFF, label="official (64)"),
               Line2D([], [], ls="", marker="o", mfc="none", mec=INK, ms=9, label="own confidence"),
               Line2D([], [], ls="", marker="s", mfc="none", mec=INK, ms=9, label="our rule"),
               Line2D([], [], ls="--", color=MUTED, label="confidence threshold only")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=fs - 1)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    if str(path).endswith("tradeoff.pdf"):
        fig.savefig(str(path)[:-4] + ".png", dpi=170)
    plt.close(fig)
    print("wrote", path)


draw(OUT / "fig_refusal_tradeoff.pdf", (10, 3.4), 10)
# poster: taller panels, larger type
draw(OUT / "fig_refusal_tradeoff_poster.pdf", (12.6, 3.55), 13)
