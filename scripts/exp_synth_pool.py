#!/usr/bin/env python3
"""Build an AC pool for the synthetic val250 topics, in the format of data/processed/ac_pool_*.json.

Used by the model x topic-set experiment (docs/experiments/synthetic_vs_official.md). The official
runs answered from BITEM's passages; synthetic topics have no other teams' passages, so we retrieve
from our own phase-1 index: BM25S over the 200-char windows, each hit widened to ~1,000 chars by
joining the 6 neighbouring windows on each side within the same article (merging their overlaps),
then re-ranked with the same cross-encoder as the official pool and capped at 50, at most 2 per
article. Gold presence (answer_hint found in the pool, normalised) is recorded but never shown to
the pipeline.

Output: data/experiments/synth_models/ac_pool_val250.json
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import bm25s
from sentence_transformers import CrossEncoder

BASE = Path(__file__).resolve().parent.parent
VAL250 = BASE / "data/synthetic_val/synthetic_topics_val250.json"
INDEX = BASE / "data/processed/own_passages/bm25s_index"
META = BASE / "data/processed/own_passages/passages_meta.pkl"
OUT = BASE / "data/experiments/synth_models/ac_pool_val250.json"

RETRIEVE_K = 200
SPAN = 6          # neighbouring windows on each side (windows overlap by about half)
TOP_K = 50
PER_DOC = 2


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split())


def widen(meta, i: int) -> str:
    """Join the window with its +-SPAN neighbours in the same article, merging word overlaps."""
    doc = meta[i]["doc_id"]
    parts = [meta[j]["text_snippet"] for j in range(i - SPAN, i + SPAN + 1)
             if 0 <= j < len(meta) and meta[j]["doc_id"] == doc]
    words = parts[0].split()
    for p in parts[1:]:
        q = p.split()
        k = next((n for n in range(min(len(words), len(q)), 2, -1) if words[-n:] == q[:n]), 0)
        words += q[k:]
    return " ".join(words)


def main():
    topics = [t for t in json.load(open(VAL250)) if t.get("answer_span")]
    print(f"{len(topics)} topics; loading index and metadata...", flush=True)
    retriever = bm25s.BM25.load(str(INDEX), load_corpus=False)
    meta = pickle.load(open(META, "rb"))
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-12-v2")

    pools, gold_in_pool = {}, {}
    for n, t in enumerate(topics, 1):
        q = t["question"]
        toks = bm25s.tokenize([q], stopwords="en", stemmer=None, return_ids=False, show_progress=False)
        res, _ = retriever.retrieve(toks, k=RETRIEVE_K, show_progress=False)
        seen_doc, cands = {}, []
        for idx in res[0]:
            idx = int(idx)
            doc = meta[idx]["doc_id"]
            if seen_doc.get(doc, 0) >= PER_DOC + 2:   # pre-cap; final cap after re-ranking
                continue
            seen_doc[doc] = seen_doc.get(doc, 0) + 1
            cands.append((idx, doc, widen(meta, idx)))
        scores = ce.predict([(q, c[2]) for c in cands], show_progress_bar=False)
        ranked = sorted(zip(scores, cands), key=lambda x: -x[0])
        kept, per_doc, seen_text = [], {}, set()
        for s, (idx, doc, text) in ranked:
            key = text[:64]
            if per_doc.get(doc, 0) >= PER_DOC or key in seen_text:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            seen_text.add(key)
            kept.append({"passage_key": ["OWN-SYNTH", len(kept) + 1], "doc_id": doc, "text": text,
                         "source_team": "OWN", "source_run": "OWN-SYNTH", "source_rank": len(kept) + 1,
                         "ce_score": float(s)})
            if len(kept) == TOP_K:
                break
        pools[t["topic_id"]] = kept
        g = norm(t.get("answer_hint", ""))
        gold_in_pool[t["topic_id"]] = bool(g) and any(g in norm(p["text"]) for p in kept)
        if n % 25 == 0:
            print(f"  {n}/{len(topics)}  gold-in-pool so far {sum(gold_in_pool.values())}/{n}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    meta_out = {"teams": ["OWN"], "top_k": TOP_K, "per_team_cap": None, "n_topics": len(pools),
                "retrieval": f"bm25s top-{RETRIEVE_K} windows, widened +-{SPAN} windows, CE re-rank, <= {PER_DOC}/article",
                "gold_in_pool": gold_in_pool}
    json.dump({"_meta": meta_out, "topics": pools}, open(OUT, "w"))
    print(f"wrote {OUT}: {len(pools)} topics, gold answer string found in pool for "
          f"{sum(gold_in_pool.values())}/{len(pools)}", file=sys.stderr)


if __name__ == "__main__":
    main()
