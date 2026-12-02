#!/usr/bin/env python3
"""Rebuild check vs a threshold on the model's own confidence, six models.

For each model on the official topics: HMR of (a) the model's own confidence, (b) the best
self-confidence threshold whose accuracy is at least that of (c), picked in hindsight, and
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

TAUS = [0, .5, .6, .7, .8, .85, .9, .92, .94, .96, .98, 1.01]
REFUSE = 0.05


def claude(m):
    g = json.load(open(BASE / "data/experiments/synth_models/analysis.json"))["models"][m]["grid"]
    ours = g["tau0_ref0_cap11.0_cap01.0"]
    thr = [g[f"tau{t:g}_refNone_cap11.0_cap01.0"] for t in TAUS]
    best = max((v["official"], t) for t, v in zip(TAUS, thr) if v["acc_official"] >= ours["acc_official"] - 1e-9)
    return {"own": thr[0]["official"], "acc_own": thr[0]["acc_official"], "best_threshold": best[0],
            "tau": best[1], "ours": ours["official"], "acc_ours": ours["acc_official"]}


def gpt(m):
    P = json.load(open(BASE / f"data/eval/nonclaude/result_{m}.json"))["per_topic"]

    def rows(rule):
        out = []
        for r in P:
            c = r["c_self"] / 100
            if r["answer"].strip().lower().startswith("i don't know"):
                out.append(QuestionResult(r["qid"], False, REFUSE, 0, 0))
                continue
            v = rule(r, c)
            out.append(QuestionResult(r["qid"], False, REFUSE, 0, 0) if v is None
                       else QuestionResult(r["qid"], r["correct"], v, 0, 0))
        return out

    acc = lambda rs: sum(x.correct for x in rs) / len(rs)
    own = rows(lambda r, c: c)
    ours = rows(lambda r, c: None if r["match"] == 0 else c)
    cap = rows(lambda r, c: min(c, {0: .25, 1: .60}.get(r["match"], 1.0)))
    thr = [(t, rows(lambda r, c, t=t: None if c < t else c)) for t in TAUS]
    best = max((hmr(rs), t) for t, rs in thr if acc(rs) >= acc(ours) - 1e-9)
    rng, idx, d = random.Random(0), range(len(own)), []
    for _ in range(5000):
        s = [rng.choice(idx) for _ in idx]
        d.append(hmr([cap[i] for i in s]) - hmr([own[i] for i in s]))
    d.sort()
    return {"own": hmr(own), "acc_own": acc(own), "best_threshold": best[0], "tau": best[1],
            "ours": hmr(ours), "acc_ours": acc(ours),
            "cap_vs_own": {"own": hmr(own), "cap": hmr(cap), "delta": hmr(cap) - hmr(own),
                           "ci95": [d[125], d[4875]]}}


def main():
    out = {m: claude(m) for m in ("haiku", "sonnet", "opus")}
    out.update({m: gpt(m) for m in ("gpt-5.6-sol", "gpt-5.6-luna", "gpt-4.1-mini")})
    json.dump(out, open(BASE / "data/experiments/synth_models/threshold_vs_rebuild.json", "w"), indent=1)
    for m, v in out.items():
        line = (f"{m:13s} own {v['own']:.3f} (acc {v['acc_own']:.2f})  best thr {v['best_threshold']:.3f} "
                f"(tau {v['tau']})  ours {v['ours']:.3f} (acc {v['acc_ours']:.2f})")
        if "cap_vs_own" in v:
            c = v["cap_vs_own"]
            line += f"  | cap {c['cap']:.3f} delta {c['delta']:+.3f} CI [{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]"
        print(line)


if __name__ == "__main__":
    main()
