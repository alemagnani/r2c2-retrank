#!/usr/bin/env python3
"""One label per (synthetic topic, answer) across the three models (model x topic-set experiment).

exp_judge_synth.py judged each model's answers with its own one-vote cache, so an identical answer
could be labelled differently for two models (2 of 166 shared pairs). Here every distinct
(topic, answer) seen by more than one model, or labelled inconsistently, is judged three more times
with the same prompt and judge; the label is the majority over all votes. Run with
PYTHONPATH=scripts/exp_cli_shim when no API key is configured.
Output: data/experiments/synth_models/synth_labels_unified.json  {"topic::answer": bool}
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_judge_synth import VAL250, judge  # noqa: E402

D = Path(__file__).resolve().parent.parent / "data/experiments/synth_models"
VOTES = 3


def main():
    topics = {t["topic_id"]: t for t in json.load(open(VAL250)) if t.get("answer_span")}
    votes, models = defaultdict(list), defaultdict(set)
    for m in ("haiku", "sonnet", "opus"):
        for q, v in json.load(open(D / f"eval_synth_{m}.json"))["per_question"].items():
            if v["candidate_answer"] and not v["judge_failed"]:
                k = f"{q}::{v['candidate_answer']}"
                votes[k].append(v["correct"])
                models[k].add(m)
    out_path = D / "synth_labels_unified.json"
    done = json.load(open(out_path)) if out_path.exists() else {}
    done = done.get("rejudged", done)   # final file format, when re-run
    client = anthropic.Anthropic()
    shared = [k for k in votes if len(models[k]) > 1]
    print(f"{len(votes)} distinct answers, {len(shared)} shared by models, "
          f"{sum(len(set(votes[k])) > 1 for k in votes)} inconsistent", flush=True)
    labels = {}
    for k in sorted(votes):
        if len(models[k]) > 1:
            if k not in done:
                q, ans = k.split("::", 1)
                extra = [judge(client, topics[q], ans) for _ in range(VOTES)]
                done[k] = {"votes": votes[k] + [x for x in extra if x is not None]}
                json.dump(done, open(out_path, "w"), indent=0)
            c = Counter(done[k]["votes"])
            labels[k] = c[True] > c[False]
        else:
            labels[k] = votes[k][0]
    changed = sum(labels[k] != v for k in votes for v in votes[k])
    json.dump({"labels": labels, "rejudged": done}, open(out_path, "w"), indent=0)
    print(f"wrote {out_path}; {changed} per-model labels changed by unification")


if __name__ == "__main__":
    main()
