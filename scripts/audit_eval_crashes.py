#!/usr/bin/env python3
"""Self-evaluator crashes ("Stage B failed: RuntimeError") were scored as incorrect answers.

For every evaluated run, recompute self-evaluated HMR with crashed topics treated as
incorrect (as reported), correct, or excluded. These are scenarios, not bounds: HMR is
nonlinear, so mixed assignments can fall outside them. Output: data/eval/ac_runs/eval_crash_bounds.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

BASE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, BASE)
from src.eval.hmr import QuestionResult, hmr  # noqa: E402

CRASH = "Stage B failed"


def main():
    out = {}
    for f in sorted(glob.glob(os.path.join(BASE, "data/eval/ac_runs/*.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        pq = d.get("per_question") if isinstance(d, dict) else None
        if not isinstance(pq, dict):
            continue
        crashed = sorted(q for q, v in pq.items() if str(v.get("answer_reason", "")).startswith(CRASH))
        base = {q: QuestionResult(q, bool(v["correct"]), float(v["confidence"]), 0, 0) for q, v in pq.items()}
        as_right = [QuestionResult(q, True, r.confidence, 0, 0) if q in crashed else r for q, r in base.items()]
        out[os.path.basename(f)[:-5]] = {
            "crashed": crashed,
            "hmr_reported": round(hmr(list(base.values())), 4),
            "hmr_crash_right": round(hmr(as_right), 4),
            "hmr_crash_excluded": round(hmr([r for q, r in base.items() if q not in crashed]), 4),
        }
    json.dump(out, open(os.path.join(BASE, "data/eval/ac_runs/eval_crash_bounds.json"), "w"), indent=2)
    for k in ["bitem_only_refined_sonnet_A", "ensemble_top1", "bitem_only_opus_A", "bitem_only_all_haiku_A",
              "bitem_only_s1_haiku_A", "bitem_only_s2_haiku_A", "bitem_only_s4_haiku_A",
              "bitem_only_refined_sonnet_A_recovered", "tier1plus2_refined_sonnet_A"]:
        print(k, out.get(k))


if __name__ == "__main__":
    main()
