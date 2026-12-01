#!/usr/bin/env python3
"""Analyse the model x topic-set experiment (scripts/exp_run_models.sh).

For Haiku 4.5, Sonnet 4.6 and Opus 4.7 (one model at every LLM stage), on the synthetic val250
topics and on the official topics:
  1. describe answers and confidence: accuracy, refusals, AUROC of self-confidence for correctness,
     confident errors (wrong at confidence >= 90), and HMR / R_O / R_U under fixed rules;
  2. "calibrate on synthetic only": pick the confidence rule on the synthetic topics, apply it
     unchanged to the official topics, and compare with the best rule picked on the official
     topics themselves (in-sample, what the submission effectively did) and with fixed rules.

Labels: synthetic = Sonnet 4.6 judge against the gold answer; official = our Sonnet 4.6
self-evaluator (scripts/ac_eval.py). Official topic 0025 is dropped (not officially scored).
Output: data/experiments/synth_models/analysis.json
"""
from __future__ import annotations

import itertools
import json
import re
import random
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src.eval.hmr import QuestionResult, hmr, reward_overconfidence, reward_underconfidence  # noqa: E402

D = BASE / "data/experiments/synth_models"
MODELS = ("haiku", "sonnet", "opus")
# Official 0039 asks for the days between two premieres; the judge's own arithmetic varies between
# calls (it scored a correct "8605" as wrong once), so the label is computed: 1995-11-19 to 2019-06-11.
FACT_LABELS = {"0039": lambda ans: re.sub(r"[^0-9]", "", ans.split("day")[0]) == "8605"}
REFUSE = 0.05


def load(set_, m):
    """Per-topic rows: answered, self-confidence c in [0,1], match_score, correct."""
    s5 = json.load(open(D / f"stage5_{set_}_{m}.json"))["topics"]
    ev = json.load(open(D / f"eval_{set_}_{m}.json"))["per_question"]
    rows = []
    for q, r in sorted(s5.items()):
        if set_ == "official" and q == "0025":
            continue
        ans = (r.get("candidate_answer") or "").strip()
        answered = bool(ans) and (r.get("n_entailed_nuggets") or 0) > 0
        e = ev.get(q, {})
        if set_ == "official":
            # ac_eval judged the Stage-5 answer; refused topics carry no label of the candidate
            correct = bool(e.get("correct")) if answered else False
            if answered and q in FACT_LABELS:
                correct = FACT_LABELS[q](ans)
            failed = answered and str(e.get("answer_reason", "")).startswith("Stage B failed")
        else:
            correct = bool(e.get("correct")) if answered else False
            failed = answered and bool(e.get("judge_failed"))
        rows.append({"q": q, "answered": answered, "c": (r.get("candidate_confidence") or 0) / 100,
                     "ms": r.get("match_score"), "correct": correct, "label_failed": failed,
                     "gold_in_pool": e.get("gold_in_pool")})
    return rows


# ---- confidence rules -------------------------------------------------------------------------
def rule_grid():
    """A small family covering the rules we actually used (raw, cap 25/60, refuse on 0)."""
    out = {}
    for tau, ms_refuse, cap1, cap0 in itertools.product((0, .5, .6, .7, .8, .9), (None, 0, 1),
                                                        (1.0, .6), (1.0, .25)):
        if ms_refuse is not None and cap0 != 1.0:
            continue          # refusing on 0 makes the 0-cap irrelevant
        if ms_refuse == 1 and cap1 != 1.0:
            continue
        out[f"tau{tau}_ref{ms_refuse}_cap1{cap1}_cap0{cap0}"] = (tau, ms_refuse, cap1, cap0)
    return out


def apply(rows, p):
    tau, ms_refuse, cap1, cap0 = p
    res = []
    for r in rows:
        if not r["answered"]:
            res.append(QuestionResult(r["q"], False, REFUSE, 0, 0))
            continue
        ms = r["ms"] if r["ms"] is not None else 2
        if r["c"] < tau or (ms_refuse is not None and ms <= ms_refuse):
            res.append(QuestionResult(r["q"], False, REFUSE, 0, 0))   # refusal: wrong at low conf
            continue
        c = r["c"]
        if ms == 1:
            c = min(c, cap1)
        if ms == 0:
            c = min(c, cap0)
        res.append(QuestionResult(r["q"], r["correct"], c, 0, 0))
    return res


FIXED = {"self-confidence only": (0, None, 1.0, 1.0),
         "cap 25/60 (AC-3/4 rule)": (0, None, .6, .25),
         "refuse on match 0 (AC-2 rule)": (0, 0, 1.0, 1.0)}


def summary(res):
    return {"HMR": round(hmr(res), 4), "R_O": round(reward_overconfidence(res), 4),
            "R_U": round(reward_underconfidence(res), 4),
            "acc": round(sum(r.correct for r in res) / len(res), 4),
            "n_wrong_answered": sum(1 for r in res if not r.correct and r.confidence > REFUSE)}


def auroc(rows):
    a = [r for r in rows if r["answered"]]
    pos = [r["c"] for r in a if r["correct"]]
    neg = [r["c"] for r in a if not r["correct"]]
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(s / (len(pos) * len(neg)), 3)


def describe(rows):
    a = [r for r in rows if r["answered"]]
    wrong = [r for r in a if not r["correct"]]
    out = {"n": len(rows), "answered": len(a), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
           "accuracy_when_answered": round(sum(r["correct"] for r in a) / max(1, len(a)), 4),
           "mean_conf_answered": round(sum(r["c"] for r in a) / max(1, len(a)), 3),
           "wrong_answered": len(wrong), "confident_errors_ge90": sum(r["c"] >= .9 for r in wrong),
           "auroc_selfconf": auroc(rows),
           "match0_answered": sum(1 for r in a if r["ms"] == 0),
           "match0_and_wrong": sum(1 for r in a if r["ms"] == 0 and not r["correct"]),
           "label_failures": sum(r["label_failed"] for r in rows)}
    if any(r["gold_in_pool"] is not None for r in rows):
        g = [r for r in rows if r["gold_in_pool"]]
        ng = [r for r in rows if r["gold_in_pool"] is False]
        out["gold_in_pool"] = len(g)
        out["accuracy_gold_in_pool"] = round(sum(r["correct"] for r in g) / max(1, len(g)), 4)
        out["accuracy_gold_not_in_pool"] = round(sum(r["correct"] for r in ng) / max(1, len(ng)), 4)
    return out


def paired_ci(rows, pa, pb, B=2000, seed=0):
    rng = random.Random(seed)
    a, b = apply(rows, pa), apply(rows, pb)
    idx = list(range(len(a)))
    d = sorted(hmr([a[i] for i in s]) - hmr([b[i] for i in s])
               for s in ([rng.choice(idx) for _ in idx] for _ in range(B)))
    return [round(d[int(.025 * B)], 4), round(d[int(.975 * B)], 4)]


def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** .5


def main():
    grid = rule_grid()
    res = {"rules_in_grid": len(grid), "models": {}}
    for m in MODELS:
        try:
            syn, off = load("synth", m), load("official", m)
        except FileNotFoundError as e:
            print(f"skip {m}: {e}")
            continue
        r = {"describe": {"synthetic": describe(syn), "official": describe(off)}, "fixed_rules": {}}
        for name, p in FIXED.items():
            r["fixed_rules"][name] = {"synthetic": summary(apply(syn, p)), "official": summary(apply(off, p))}
        best_syn = max(grid, key=lambda k: hmr(apply(syn, grid[k])))
        best_off = max(grid, key=lambda k: hmr(apply(off, grid[k])))
        r["calibrate_on_synthetic"] = {
            "rule_chosen_on_synthetic": best_syn,
            "synthetic_HMR_in_sample": summary(apply(syn, grid[best_syn])),
            "official_HMR_when_transferred": summary(apply(off, grid[best_syn])),
            "rule_chosen_on_official_in_sample": best_off,
            "official_HMR_in_sample_best": summary(apply(off, grid[best_off])),
            "transferred_minus_selfconf_official_ci95": paired_ci(off, grid[best_syn], FIXED["self-confidence only"]),
            "transferred_minus_selfconf_official": round(hmr(apply(off, grid[best_syn]))
                                                         - hmr(apply(off, FIXED["self-confidence only"])), 4),
        }
        # Refusing is cheap under HMR (a refusal is a wrong answer at confidence 0.05), so the
        # unconstrained best rule buys HMR with accuracy. Two narrower families, chosen on synthetic:
        families = {"no refusal (caps only)": {k: p for k, p in grid.items() if p[0] == 0 and p[1] is None},
                    "refuse only on match 0": {k: p for k, p in grid.items() if p[0] == 0}}
        r["calibrate_on_synthetic_by_family"] = {}
        for fam, g in families.items():
            bs = max(g, key=lambda k: hmr(apply(syn, g[k])))
            bo = max(g, key=lambda k: hmr(apply(off, g[k])))
            r["calibrate_on_synthetic_by_family"][fam] = {
                "chosen_on_synthetic": bs, "official_when_transferred": summary(apply(off, g[bs])),
                "chosen_on_official": bo, "official_in_sample": summary(apply(off, g[bo]))}
        # Does the synthetic ranking of rules predict the official ranking? Spearman over the grid.
        ks = sorted(grid)
        hs = [hmr(apply(syn, grid[k])) for k in ks]
        ho = [hmr(apply(off, grid[k])) for k in ks]
        r["rule_rank_spearman_synth_vs_official"] = round(spearman(hs, ho), 3)
        r["grid"] = {k: {"synthetic": round(a, 4), "official": round(b, 4),
                         "acc_synthetic": summary(apply(syn, grid[k]))["acc"],
                         "acc_official": summary(apply(off, grid[k]))["acc"]} for k, a, b in zip(ks, hs, ho)}
        res["models"][m] = r
    json.dump(res, open(D / "analysis.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
