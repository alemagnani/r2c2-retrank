#!/usr/bin/env python3
"""How much did choosing the submitted AC configuration on the 65 official topics inflate HMR?

All candidate runs in data/eval/ac_runs were scored (pre-deadline, May 4-9 2026) by our Claude
self-evaluator on the 65 official topics, and the submitted runs were picked from them. This
script estimates the optimism of that in-sample selection by repeated split-half selection:
pick the best candidate on a random half of the topics, then score it on the other half.

Output: data/eval/ac_runs/selection_optimism.json
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.eval.hmr import QuestionResult, hmr  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(BASE, "data/eval/ac_runs")
SUBMITTED = {
    "retrank-AC-1": "ensemble_top1",
    "retrank-AC-2": "bitem_only_refined_sonnet_A",
    "retrank-AC-3": "bitem_only_refined_sonnet_A_recovered",
    "retrank-AC-4": "tier1plus2_refined_sonnet_A",
}
# A configuration fixed before seeing any AC result: plain pipeline on the first planned pool.
A_PRIORI = "broad_A"
# Pinned input manifest: the 38 saved 65-topic candidates as of 2026-12-01.
CANDIDATES = (
    "bitem_only_all_haiku_A",
    "bitem_only_broad_A",
    "bitem_only_hybrid_SHSH_A",
    "bitem_only_opus_A",
    "bitem_only_refined_sonnet_A",
    "bitem_only_refined_sonnet_A_recovered",
    "bitem_only_s1_haiku_A",
    "bitem_only_s2_haiku_A",
    "bitem_only_s4_haiku_A",
    "broad_A",
    "broad_B",
    "ensemble",
    "ensemble_top1",
    "ensemble_top12",
    "ensemble_top2",
    "ensemble_top3",
    "ensemble_top4",
    "ensemble_top5",
    "ensemble_top7",
    "ensemble_top9",
    "error404_only_broad_A",
    "error404_only_refined_sonnet_A",
    "per_topic_best",
    "per_topic_best_maxconf",
    "refined_ce_A",
    "refined_ce_B",
    "refined_lexical_A",
    "refined_lexical_B",
    "refined_sonnet_A",
    "refined_sonnet_B",
    "retrank_only_broad_A",
    "retrank_only_refined_sonnet_A",
    "retrank_plus_error404_broad_A",
    "retrank_plus_error404_refined_sonnet_A",
    "tier1plus2_broad_A",
    "tier1plus2_refined_sonnet_A",
    "waterlooclarke_only_broad_A",
    "waterlooclarke_only_refined_sonnet_A",
)
CRASH = "Stage B failed"  # self-evaluator API failure, scored as incorrect


def load(crash_as_right=False):
    cands = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        name = os.path.basename(f)[:-5]
        if name.endswith("_opus_judge"):
            continue
        try:
            d = json.load(open(f))
        except Exception:
            continue
        pq = d.get("per_question") if isinstance(d, dict) else None
        if not isinstance(pq, dict) or len(pq) != 65:
            continue
        crashed = lambda v: str(v.get("answer_reason", "")).startswith(CRASH)
        cands[name] = {k: QuestionResult(k, bool(v["correct"]) or (crash_as_right and crashed(v)),
                                         float(v["confidence"]), 0, 0)
                       for k, v in pq.items()}
    assert sorted(cands) == sorted(CANDIDATES), "candidate set differs from the pinned manifest"
    return cands


def score(run, topics):
    return hmr([run[t] for t in topics])


def split_half(cands, topics, B=2000, seed=0):
    names = sorted(cands)
    rng = random.Random(seed)
    h = len(topics) // 2 + len(topics) % 2
    dev_l, test_l = [], []
    for _ in range(B):
        t = topics[:]
        rng.shuffle(t)
        dev, test = t[:h], t[h:]
        pick = max(names, key=lambda n: score(cands[n], dev))
        dev_l.append(score(cands[pick], dev))
        test_l.append(score(cands[pick], test))
    return round(sum(dev_l) / B - sum(test_l) / B, 4)


def main():
    cands = load()
    topics = sorted(next(iter(cands.values())))
    names = sorted(cands)
    full = {n: score(cands[n], topics) for n in names}
    best_full = max(names, key=full.get)
    rng = random.Random(0)
    B = 2000
    sel_dev, sel_test, apriori_test, oracle_test, chosen = [], [], [], [], {}
    for _ in range(B):
        t = topics[:]
        rng.shuffle(t)
        dev, test = t[:33], t[33:]
        dev_s = {n: score(cands[n], dev) for n in names}
        pick = max(names, key=dev_s.get)
        chosen[pick] = chosen.get(pick, 0) + 1
        test_s = {n: score(cands[n], test) for n in names}
        sel_dev.append(dev_s[pick])
        sel_test.append(test_s[pick])
        apriori_test.append(test_s[A_PRIORI])
        oracle_test.append(max(test_s.values()))
    mean = lambda x: sum(x) / len(x)
    out = {
        "n_candidates": len(names),
        "n_topics": len(topics),
        "splits": B,
        "full_hmr": {n: round(full[n], 4) for n in sorted(names, key=lambda n: -full[n])},
        "best_in_sample": best_full,
        "submitted_full_hmr": {k: round(full[v], 4) for k, v in SUBMITTED.items()},
        "split_half": {
            "selected_on_dev_hmr_dev": round(mean(sel_dev), 4),
            "selected_on_dev_hmr_test": round(mean(sel_test), 4),
            "optimism": round(mean(sel_dev) - mean(sel_test), 4),
            "apriori_config_hmr_test": round(mean(apriori_test), 4),
            "gain_of_selection_over_apriori": round(mean(sel_test) - mean(apriori_test), 4),
            "oracle_hmr_test": round(mean(oracle_test), 4),
            "most_often_chosen": sorted(chosen.items(), key=lambda kv: -kv[1])[:6],
        },
        # Same procedure under alternative choices (the reported number is the first one).
        "optimism_sensitivity": {
            "reported_65_topics_crashes_wrong": round(mean(sel_dev) - mean(sel_test), 4),
            "64_official_topics": split_half(cands, [t for t in topics if t != "0025"]),
            "crashes_as_correct": split_half(load(crash_as_right=True), topics),
        },
        "candidates": names,
    }
    json.dump(out, open(os.path.join(RUNS, "selection_optimism.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "full_hmr"}, indent=2))
    print("top 10 by full HMR:", list(out["full_hmr"].items())[:10])


if __name__ == "__main__":
    main()
