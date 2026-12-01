#!/usr/bin/env python3
"""What did the verifier actually do in the submitted main run (retrank-AC-2)?

Recomputes self-evaluated HMR (65 topics, labels from our Claude self-evaluator) for the
same answers under four confidence rules:
  raw        - model self-confidence; only Stage-1 refusals/empty answers get 5
  capA       - the rule described in the paper: match 0 -> cap 25, 1 -> cap 60, 2 -> unchanged
  refuse0    - what AC-2 actually submitted: match 0 -> "I don't know" at 5
  saturate   - AC-1: refuse0, then every answered topic set to 100
Labels: answers with match_score 2 use the main run's self-eval label. The two answered topics
with match_score 0 need labels for the kept candidate answer:
  0039 "8636": wrong by direct check (premiere-to-premiere is 8,605 days; the self-eval record
        for it is an evaluator crash, so it is not used);
  0065: correct (genuine self-eval judgment in bitem_only_refined_sonnet_A_recovered).
Stage-4 for 0039 was itself an API failure ("verifier failed: RuntimeError") converted to
match_score 0. Rules suffixed _nocrash treat that topic as if the verifier had returned no
information (self-confidence kept).
Scored on all 65 topics and on the 64 officially scored topics (0025 omitted officially).

Output: data/eval/ac_runs/stage5_counterfactuals.json
"""
from __future__ import annotations

import json
import os
import random
import sys

BASE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, BASE)
from src.eval.hmr import QuestionResult, hmr, reward_overconfidence, reward_underconfidence  # noqa: E402

S5 = json.load(open(os.path.join(BASE, "data/processed/ac_stage5_bitem_only_refined_sonnet_A.json")))["topics"]
MAIN = json.load(open(os.path.join(BASE, "data/eval/ac_runs/bitem_only_refined_sonnet_A.json")))["per_question"]
KEPT = json.load(open(os.path.join(BASE, "data/eval/ac_runs/bitem_only_refined_sonnet_A_recovered.json")))["per_question"]


# Labels for the two topics the verifier refused (match_score 0), which the main run never judged.
# 0065: from the recovered self-evaluation of the same answer. 0039: that self-evaluation crashed,
# so the label comes from a factual check ("8636" days; the saved dates give 8605) -> wrong.
# Official per-topic labels are not available; official AC-3 accuracy/R_O are consistent with this.
LABEL_MS0 = {"0039": False, "0065": True}
assert KEPT["0065"]["correct"] is True
assert str(KEPT["0039"].get("answer_reason", "")).startswith("Stage B failed")
VERIFIER_CRASHED = {"0039"}
OFFICIAL_OMITTED = {"0025"}


def rows(rule, topics=None):
    out = []
    nocrash = rule.endswith("_nocrash")
    rule = rule.replace("_nocrash", "")
    for q in sorted(topics or S5):
        r = S5[q]
        ms = r["match_score"]
        no_answer = not (r.get("candidate_answer") or r.get("answer") or "").strip() or r["n_entailed_nuggets"] == 0
        if no_answer:
            out.append(QuestionResult(q, False, 0.05, 0, 0))
            continue
        c_self = r["candidate_confidence"] / 100
        if nocrash and q in VERIFIER_CRASHED:
            ms = 2
        correct = MAIN[q]["correct"] if q not in LABEL_MS0 else LABEL_MS0[q]
        if rule == "raw":
            c = c_self
        elif rule == "capA":
            c = min(c_self, {0: 0.25, 1: 0.60, 2: 1.0}[ms])
        elif rule in ("refuse0", "saturate"):
            if ms == 0:
                out.append(QuestionResult(q, False, 0.05, 0, 0))
                continue
            c = 1.0 if rule == "saturate" else c_self
        out.append(QuestionResult(q, correct, c, 0, 0))
    return out


def summary(rs):
    return {"HMR": round(hmr(rs), 4), "R_O": round(reward_overconfidence(rs), 4),
            "R_U": round(reward_underconfidence(rs), 4),
            "n_wrong": sum(not r.correct for r in rs), "acc": round(sum(r.correct for r in rs) / len(rs), 4)}


RULES = ("raw", "capA", "refuse0", "saturate", "capA_nocrash", "refuse0_nocrash", "saturate_nocrash")


def paired_bootstrap(topics, B=5000):
    rng = random.Random(0)
    a, b = rows("refuse0", topics), rows("raw", topics)
    idx = list(range(len(a)))
    d = []
    for _ in range(B):
        s = [rng.choice(idx) for _ in idx]
        d.append(hmr([a[i] for i in s]) - hmr([b[i] for i in s]))
    d.sort()
    return {"delta": round(hmr(a) - hmr(b), 4), "ci95": [round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]}


def main():
    res = {rule: summary(rows(rule)) for rule in RULES}
    off = sorted(set(S5) - OFFICIAL_OMITTED)
    res["on_64_official_topics"] = {rule: summary(rows(rule, off)) for rule in RULES}
    # check against the evaluated submitted runs
    res["check_AC2_selfeval_HMR"] = round(hmr([QuestionResult(q, v["correct"], v["confidence"], 0, 0) for q, v in MAIN.items()]), 4)
    res["match_score_counts"] = {str(k): sum(1 for r in S5.values() if r["match_score"] == k) for k in (0, 1, 2)}
    res["verifier_triggered_topics"] = {q: {"candidate_confidence": S5[q]["candidate_confidence"], "candidate_correct": LABEL_MS0[q],
                                            "verifier_api_failure": q in VERIFIER_CRASHED}
                                        for q in sorted(S5) if S5[q]["match_score"] == 0 and S5[q]["n_entailed_nuggets"] > 0}
    # paired topic bootstrap of refuse0 - raw (self-eval 65 topics, and the 64 official topics)
    res["refuse0_minus_raw"] = paired_bootstrap(None)
    res["on_64_official_topics"]["refuse0_minus_raw"] = paired_bootstrap(off)
    json.dump(res, open(os.path.join(BASE, "data/eval/ac_runs/stage5_counterfactuals.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
