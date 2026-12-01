#!/usr/bin/env python3
"""Re-judge the self-evaluator records that failed ("Stage B failed: RuntimeError").

Cause (found 2026-12-01): on counting and date-arithmetic questions the judge often works the
arithmetic out in prose before its JSON; ac_eval parsed the reply strictly, so every retry
failed and the topic was scored wrong. Here each distinct failed input (question, answer,
entailed nuggets) is judged again with the same prompt and model (Sonnet 4.6), three times, by
majority; the parser takes the last JSON object in the reply. Topic 0039 (days between two
premieres) is labelled by computation instead (1995-11-19 to 2019-06-11 = 8605 days), because the
judge's own arithmetic varies.

Run with PYTHONPATH=scripts/exp_cli_shim when no API key is configured.
Output: data/eval/ac_runs/eval_crash_rejudged.json
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter

import anthropic

BASE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(__file__))
from ac_eval import ANSWER_EVAL_PROMPT  # noqa: E402
from src.eval.hmr import QuestionResult, hmr  # noqa: E402

CRASH = "Stage B failed"
MODEL = "claude-sonnet-4-6"
VOTES = 3


def fact_0039(answer: str) -> bool:
    return re.sub(r"[^0-9]", "", answer.split("day")[0]) == "8605"


def judge_once(client, prompt):
    r = client.messages.create(model=MODEL, max_tokens=400, messages=[{"role": "user", "content": prompt}])
    blocks = re.findall(r"\{[^{}]*\}", r.content[0].text)
    for b in reversed(blocks):
        try:
            v = json.loads(b)
            if "correct" in v:
                return bool(v["correct"])
        except json.JSONDecodeError:
            continue
    return None


def main():
    client = anthropic.Anthropic()
    runs, inputs = {}, {}
    for f in sorted(glob.glob(os.path.join(BASE, "data/eval/ac_runs/*.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        pq = d.get("per_question") if isinstance(d, dict) else None
        if not isinstance(pq, dict) or not any(str(v.get("answer_reason", "")).startswith(CRASH) for v in pq.values()):
            continue
        runs[os.path.basename(f)[:-5]] = pq
        for q, v in pq.items():
            if str(v.get("answer_reason", "")).startswith(CRASH):
                nugs = [n["text"] for n in v.get("nuggets", []) if n.get("entailed")]
                key = json.dumps([q, v["answer"], nugs])
                inputs[key] = (q, v["question"], v["answer"], nugs)

    labels = {}
    for n, (key, (q, question, answer, nugs)) in enumerate(sorted(inputs.items()), 1):
        if q == "0039":
            labels[key] = {"correct": fact_0039(answer), "votes": "computed"}
            continue
        block = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(nugs))
        prompt = ANSWER_EVAL_PROMPT.format(question=question, answer=answer, nuggets_block=block)
        votes = [judge_once(client, prompt) for _ in range(VOTES)]
        c = Counter(v for v in votes if v is not None)
        labels[key] = {"correct": c.most_common(1)[0][0] if c else None, "votes": votes}
        print(f"  {n}/{len(inputs)} {q} {answer[:40]!r} -> {labels[key]}", flush=True)

    out = {"n_distinct_inputs": len(inputs), "judge": MODEL, "votes_per_input": VOTES, "inputs": [], "runs": {}}
    for key, (q, _qq, answer, _n) in sorted(inputs.items()):
        out["inputs"].append({"topic": q, "answer": answer, **labels[key]})
    for name, pq in runs.items():
        rows = []
        for q, v in pq.items():
            correct = bool(v["correct"])
            if str(v.get("answer_reason", "")).startswith(CRASH):
                nugs = [x["text"] for x in v.get("nuggets", []) if x.get("entailed")]
                lab = labels[json.dumps([q, v["answer"], nugs])]["correct"]
                correct = bool(lab) if lab is not None else False
            rows.append(QuestionResult(q, correct, float(v["confidence"]), 0, 0))
        before = hmr([QuestionResult(q, bool(v["correct"]), float(v["confidence"]), 0, 0) for q, v in pq.items()])
        out["runs"][name] = {"hmr_reported": round(before, 4), "hmr_rejudged": round(hmr(rows), 4),
                             "n_crashed": sum(str(v.get("answer_reason", "")).startswith(CRASH) for v in pq.values())}
    json.dump(out, open(os.path.join(BASE, "data/eval/ac_runs/eval_crash_rejudged.json"), "w"), indent=1)
    lab = [x for x in out["inputs"]]
    print(f"{len(lab)} inputs: {sum(1 for x in lab if x['correct'])} correct, "
          f"{sum(1 for x in lab if x['correct'] is False)} wrong, {sum(1 for x in lab if x['correct'] is None)} unresolved")
    for k in ("bitem_only_opus_A", "bitem_only_all_haiku_A", "bitem_only_s1_haiku_A", "bitem_only_s2_haiku_A",
              "bitem_only_s4_haiku_A", "bitem_only_refined_sonnet_A_recovered", "tier1plus2_refined_sonnet_A"):
        if k in out["runs"]:
            print(k, out["runs"][k])


if __name__ == "__main__":
    main()
