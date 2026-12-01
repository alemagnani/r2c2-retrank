#!/usr/bin/env python3
"""Judge synthetic-topic answers against their gold answers (model x topic-set experiment).

Each non-empty candidate answer from Stage 5 is judged by Sonnet 4.6 against the topic's gold
answer (answer_hint) and its source sentence (answer_span). The candidate answer is judged even
where the Stage-5 rule refused, so any confidence rule can be scored offline from one set of labels.
Output keeps the per-topic features the rules use (self-confidence, match_score, entailed nuggets).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import anthropic

BASE = Path(__file__).resolve().parent.parent
VAL250 = BASE / "data/synthetic_val/synthetic_topics_val250.json"
POOL = BASE / "data/experiments/synth_models/ac_pool_val250.json"
MODEL = "claude-sonnet-4-6"

PROMPT = """You are grading an answer to a movie question against a reference answer.

Question: {question}
Reference answer: {gold}
Source sentence for the reference: {span}

System answer: {answer}

The system answer is correct if it gives the same fact as the reference (extra correct detail is
fine; a different entity, number or date, or only a vague or partial answer, is incorrect).
Reply with JSON only: {{"correct": true or false}}"""


def judge(client, t, answer, retries=4):
    p = PROMPT.format(question=t["question"], gold=t["answer_hint"], span=t["answer_span"], answer=answer)
    for _ in range(retries):
        try:
            r = client.messages.create(model=MODEL, max_tokens=20, messages=[{"role": "user", "content": p}])
            m = re.search(r'"correct"\s*:\s*(true|false)', r.content[0].text)
            if m:
                return m.group(1) == "true"
        except Exception as e:  # noqa: BLE001
            print(f"  judge error: {e}", file=sys.stderr)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage5", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    topics = {t["topic_id"]: t for t in json.load(open(VAL250)) if t.get("answer_span")}
    gold_in_pool = json.load(open(POOL))["_meta"]["gold_in_pool"]
    s5 = json.load(open(a.stage5))["topics"]
    cache = json.load(open(a.cache)) if Path(a.cache).exists() else {}
    client = anthropic.Anthropic()
    out = {}
    for n, (q, r) in enumerate(sorted(s5.items()), 1):
        ans = (r.get("candidate_answer") or "").strip()
        key = f"{q}::{ans}"
        if not ans:
            correct = False
        elif key in cache:
            correct = cache[key]
        else:
            correct = judge(client, topics[q], ans)
            if correct is not None:
                cache[key] = correct
                json.dump(cache, open(a.cache, "w"))
        out[q] = {"candidate_answer": ans, "candidate_confidence": r.get("candidate_confidence"),
                  "match_score": r.get("match_score"), "n_entailed_nuggets": r.get("n_entailed_nuggets"),
                  "stage5_answer": r.get("answer"), "stage5_confidence": r.get("confidence"),
                  "correct": correct, "judge_failed": correct is None, "gold_in_pool": gold_in_pool.get(q)}
        if n % 50 == 0:
            print(f"  judged {n}/{len(s5)}", flush=True)
    json.dump({"judge": MODEL, "per_question": out}, open(a.output, "w"), indent=1)
    lab = [v for v in out.values() if v["candidate_answer"] and not v["judge_failed"]]
    print(f"{a.output}: {len(out)} topics, {len(lab)} answered and judged, "
          f"{sum(v['correct'] for v in lab)} correct, {sum(v['judge_failed'] for v in out.values())} judge failures")


if __name__ == "__main__":
    main()
