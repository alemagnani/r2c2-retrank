#!/usr/bin/env python3
"""Sweep the confidence assigned when the verifier disagrees (match_score 0), the AC-3 rule
with its 25 replaced by every value from 0 to 100 (partial match keeps the 60 cap). Answers and
labels are fixed, so accuracy does not move; refusing instead ("I don't know" at 0.05, the AC-2
rule) is shown for comparison.

Submitted main run: 64 officially scored topics, labels as in audit_stage5_counterfactuals.py
(cap 25 reproduces official AC-3). Experiment: exp_analyze.load() rows for each model and set.
Output: data/experiments/synth_models/cap_sweep.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))
from src.eval.hmr import QuestionResult, hmr  # noqa: E402
import audit_stage5_counterfactuals as AU  # noqa: E402
import exp_analyze as EX  # noqa: E402

CAPS = [i / 100 for i in range(0, 101, 5)]


def submitted_rows():
    rows = []
    for q in sorted(set(AU.S5) - AU.OFFICIAL_OMITTED):
        r = AU.S5[q]
        answered = bool((r.get("candidate_answer") or "").strip()) and r["n_entailed_nuggets"] > 0
        correct = AU.LABEL_MS0.get(q, AU.MAIN[q]["correct"]) if answered else False
        rows.append({"q": q, "answered": answered, "c": r["candidate_confidence"] / 100,
                     "ms": r["match_score"], "correct": correct})
    return rows


def score(rows, cap0, refuse=False):
    res = []
    for r in rows:
        if not r["answered"]:
            res.append(QuestionResult(r["q"], False, EX.REFUSE, 0, 0))
            continue
        ms = r["ms"] if r["ms"] is not None else 2
        if refuse and ms == 0:
            res.append(QuestionResult(r["q"], False, EX.REFUSE, 0, 0))
            continue
        c = r["c"]
        if ms == 1:
            c = min(c, 0.60)
        if ms == 0:
            c = min(c, cap0)
        res.append(QuestionResult(r["q"], r["correct"], c, 0, 0))
    acc = sum(x.correct for x in res) / len(res)
    return round(hmr(res), 4), round(acc, 4)


def sweep(rows):
    n0 = sum(1 for r in rows if r["answered"] and r["ms"] == 0)
    n0_right = sum(1 for r in rows if r["answered"] and r["ms"] == 0 and r["correct"])
    return {"n_disagree": n0, "n_disagree_correct": n0_right,
            "cap": {str(int(c * 100)): score(rows, c) for c in CAPS},
            "refuse": score(rows, 0, refuse=True)}


def main():
    out = {"submitted_AC_official64": sweep(submitted_rows())}
    for m in ("haiku", "sonnet", "opus"):
        for set_ in ("official", "synth"):
            out[f"{m}_{set_}"] = sweep(EX.load(set_, m))
    json.dump(out, open(BASE / "data/experiments/synth_models/cap_sweep.json", "w"), indent=1)
    for k, v in out.items():
        c = v["cap"]
        print(f"{k:24s} disagree {v['n_disagree']:>3} (right {v['n_disagree_correct']:>2})  "
              f"cap0 {c['0']}  cap25 {c['25']}  cap50 {c['50']}  cap100 {c['100']}  refuse {v['refuse']}")


if __name__ == "__main__":
    main()
