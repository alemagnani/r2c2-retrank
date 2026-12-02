#!/usr/bin/env python3
"""Rebuild check vs a threshold on the model's own confidence, six models.

For each model on the official topics: HMR of (a) the model's own confidence, (b) the best
self-confidence threshold whose accuracy is at least that of (c), picked in hindsight over every
cut-off (each observed confidence value, plus refuse-all), and
(c) refusing when the rebuilt (nuggets-only) answer differs (match_score 0, the AC-2 rule).
Claude: one model end to end, our Claude judge (analysis.json grid). GPT: streamlined pipeline,
GPT-5.5 judge (data/eval/nonclaude). Refusals ("I don't know") are wrong at confidence 0.05 in
every arm. Also re-derives the GPT cap-vs-own deltas with refusals scored the same way in both
arms (the saved OFF arm kept the model's confidence on refusals), with paired bootstrap CIs.
Output: data/experiments/synth_models/threshold_vs_rebuild.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src.eval.hmr import QuestionResult, hmr  # noqa: E402

REFUSE = 0.05


def items_claude(m):
    sys.path.insert(0, str(BASE / "scripts"))
    import exp_analyze as EX
    return [{"q": r["q"], "answered": r["answered"], "c": r["c"], "ms": r["ms"], "correct": r["correct"]}
            for r in EX.load("official", m)]


def items_gpt(m):
    P = json.load(open(BASE / f"data/eval/nonclaude/result_{m}.json"))["per_topic"]
    return [{"q": r["qid"], "answered": not r["answer"].strip().lower().startswith("i don't know"),
             "c": r["c_self"] / 100, "ms": r["match"], "correct": r["correct"]} for r in P]


def rows(items, rule):
    out = []
    for r in items:
        v = rule(r) if r["answered"] else None
        out.append(QuestionResult(r["q"], False, REFUSE, 0, 0) if v is None
                   else QuestionResult(r["q"], r["correct"], v, 0, 0))
    return out


def acc(rs):
    return sum(x.correct for x in rs) / len(rs)


def compare(items, with_cap=False):
    own = rows(items, lambda r: r["c"])
    ours = rows(items, lambda r: None if r["ms"] == 0 else r["c"])
    cs = sorted({r["c"] for r in items if r["answered"]})
    best = max((hmr(rs), t, acc(rs)) for t in [0.0] + cs + [max(cs) + 1e-6]
               for rs in [rows(items, lambda r, t=t: None if r["c"] < t else r["c"])]
               if acc(rs) >= acc(ours) - 1e-9)
    out = {"own": hmr(own), "acc_own": acc(own), "best_threshold": best[0], "tau": best[1],
           "acc_threshold": best[2], "ours": hmr(ours), "acc_ours": acc(ours), "n": len(items)}
    if with_cap:
        cap = rows(items, lambda r: min(r["c"], {0: .25, 1: .60}.get(r["ms"], 1.0)))
        rng, idx, d = random.Random(0), range(len(own)), []
        for _ in range(5000):
            s_ = [rng.choice(idx) for _ in idx]
            d.append(hmr([cap[i] for i in s_]) - hmr([own[i] for i in s_]))
        d.sort()
        out["cap_vs_own"] = {"own": hmr(own), "cap": hmr(cap), "delta": hmr(cap) - hmr(own),
                             "ci95": [d[125], d[4875]]}
    return out


def main():
    out = {m: compare(items_claude(m)) for m in ("haiku", "sonnet", "opus")}
    out.update({m: compare(items_gpt(m), with_cap=True) for m in ("gpt-5.6-sol", "gpt-5.6-luna", "gpt-4.1-mini")})
    json.dump(out, open(BASE / "data/experiments/synth_models/threshold_vs_rebuild.json", "w"), indent=1)
    for m, v in out.items():
        line = (f"{m:13s} own {v['own']:.3f} (acc {v['acc_own']:.2f})  best thr {v['best_threshold']:.3f} "
                f"(tau {v['tau']:.2f}, acc {v['acc_threshold']:.2f})  ours {v['ours']:.3f} (acc {v['acc_ours']:.2f})")
        if "cap_vs_own" in v:
            c = v["cap_vs_own"]
            line += f"  | cap {c['cap']:.3f} delta {c['delta']:+.3f} CI [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]"
        print(line)


if __name__ == "__main__":
    main()
