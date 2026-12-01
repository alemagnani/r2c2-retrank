#!/usr/bin/env python3
"""Same-rule ablation contrasts after re-judging evaluator failures (audit F10).

The camera-ready compared the model swaps and the wider pool (all Stage-5 variant A, the 25/60 cap)
against the main run under the refusal rule (0.963), which mixes two confidence rules. Here every
contrast is against the main configuration under the same cap rule
(bitem_only_refined_sonnet_A_recovered), with crashed records replaced by their re-judged label
(data/eval/ac_runs/eval_crash_rejudged.json; topic 0039 by computation). Self-evaluated, 65 topics.
Paired percentile bootstrap over topics, B=2000.
Output: data/eval/ac_runs/rejudged_contrasts.json
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

BASE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, BASE)
from src.eval.hmr import QuestionResult, hmr  # noqa: E402

D = os.path.join(BASE, "data/eval/ac_runs")
CRASH = "Stage B failed"
BASELINE = "bitem_only_refined_sonnet_A_recovered"
CONTRASTS = {"Opus at Stage 1": "bitem_only_opus_A", "mostly Haiku (Stage 3 Sonnet)": "bitem_only_all_haiku_A",
             "Haiku at Stage 1": "bitem_only_s1_haiku_A", "Haiku at Stage 2": "bitem_only_s2_haiku_A",
             "Haiku at Stage 4": "bitem_only_s4_haiku_A", "wider pool (AC-4 candidate)": "tier1plus2_refined_sonnet_A"}


def key(q, v):
    """The input key audit_rejudge_crashes.py judged: (topic, answer, entailed nugget texts)."""
    return json.dumps([q, v["answer"], [n["text"] for n in v.get("nuggets", []) if n.get("entailed")]])


def labels():
    """Rebuild the re-judge script's keys; its output lists the inputs in sorted-key order."""
    keys = set()
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
        try:
            pq = json.load(open(f)).get("per_question")
        except Exception:
            continue
        if isinstance(pq, dict):
            keys |= {key(q, v) for q, v in pq.items() if str(v.get("answer_reason", "")).startswith(CRASH)}
    inputs = json.load(open(os.path.join(D, "eval_crash_rejudged.json")))["inputs"]
    keys = sorted(keys)
    assert len(keys) == len(inputs)
    for k, x in zip(keys, inputs):
        assert json.loads(k)[:2] == [x["topic"], x["answer"]], k
    return {k: x["correct"] for k, x in zip(keys, inputs)}


def rows(name, lab):
    pq = json.load(open(os.path.join(D, name + ".json")))["per_question"]
    res = {}
    for q, v in pq.items():
        c = bool(v["correct"])
        if str(v.get("answer_reason", "")).startswith(CRASH):
            c = bool(lab[key(q, v)])
        res[q] = QuestionResult(q, c, float(v["confidence"]), 0, 0)
    return res


def main():
    lab = labels()
    base = rows(BASELINE, lab)
    out = {"baseline": BASELINE, "baseline_hmr": round(hmr(list(base.values())), 4), "contrasts": {}}
    for label, name in CONTRASTS.items():
        r = rows(name, lab)
        qs = sorted(set(r) & set(base))
        assert len(qs) == len(base), name
        rng = random.Random(0)
        d = sorted(hmr([r[q] for q in s]) - hmr([base[q] for q in s])
                   for s in ([rng.choice(qs) for _ in qs] for _ in range(2000)))
        out["contrasts"][label] = {"run": name, "hmr": round(hmr([r[q] for q in qs]), 4),
                                   "delta": round(hmr([r[q] for q in qs]) - hmr([base[q] for q in qs]), 4),
                                   "ci95": [round(d[50], 4), round(d[1949], 4)]}
    json.dump(out, open(os.path.join(D, "rejudged_contrasts.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
