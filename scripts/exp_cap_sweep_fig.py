#!/usr/bin/env python3
"""Figure for exp_cap_sweep.py: HMR against the confidence given when the verifier disagrees."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
S = json.load(open(BASE / "data/experiments/synth_models/cap_sweep.json"))
SYN, OFF, INK, MUTED = "#2a78d6", "#eb6834", "#14213D", "#6b6b6b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8ccd4", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
panels = [("Submitted run (AC-3 answers)", [("submitted_AC_official64", OFF, "official (64)")]),
          ("Haiku 4.5", [("haiku_official", OFF, "official (64)"), ("haiku_synth", SYN, "synthetic (246)")]),
          ("Sonnet 4.6", [("sonnet_official", OFF, "official (64)"), ("sonnet_synth", SYN, "synthetic (246)")]),
          ("Opus 4.7", [("opus_official", OFF, "official (64)"), ("opus_synth", SYN, "synthetic (246)")])]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True)
for ax, (title, series) in zip(axes, panels):
    ax.grid(color="#eceef1", lw=0.6)
    ax.set_axisbelow(True)
    ax.axvline(25, color=MUTED, lw=0.8, ls=":")
    for key, col, lab in series:
        d = S[key]
        xs = [int(k) for k in d["cap"]]
        ax.plot(xs, [d["cap"][k][0] for k in d["cap"]], color=col, lw=2, label=f"{lab}: keep answer")
        h, acc = d["refuse"]
        ax.axhline(h, color=col, lw=1.2, ls="--", label=f"{lab}: refuse instead")
        a_keep = d["cap"]["0"][1]
        ax.annotate(f"refuse: acc {acc:.2f} vs {a_keep:.2f}", (100, h), xytext=(99, h + 0.012),
                    ha="right", fontsize=7.5, color=col)
    sub = "\n".join(f"{lab.split(' ')[0]}: {S[k]['n_disagree']} disagree, {S[k]['n_disagree_correct']} right"
                     for k, _, lab in series)
    ax.set_title(f"{title}\n{sub}", color=INK, fontsize=8.5)
    ax.set_xlabel("confidence on disagreement (0–100)")
    ax.set_xlim(0, 100)
    ax.text(26, 0.97, "AC-3", fontsize=7.5, color=MUTED, va="top")
axes[0].set_ylabel("HMR")
axes[0].set_ylim(0.28, 1.0)
axes[1].legend(loc="lower left", frameon=False, fontsize=7.5, bbox_to_anchor=(0.0, 0.02))
fig.tight_layout()
for name in ("fig_cap_sweep.pdf", "fig_cap_sweep.png"):
    fig.savefig(BASE / "docs/figures" / name, dpi=160)
print("wrote docs/figures/fig_cap_sweep.{pdf,png}")
