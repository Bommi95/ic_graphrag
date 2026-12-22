"""
Scores one chunking strategy on the retrieval test set (eval/questions.jsonl).

  1. Index: the papers the questions come from, plus random distractor papers
     (--papers in total), chunked with the strategy from chunk_experiments.py.
  2. Embed each child (header + text) with BGE-M3. Cached on disk, so rerunning
     the same strategy and paper set is instant.
  3. For each question: cosine similarity against all children, take the top k.
  4. A child is a hit if it contains the question's evidence quote; a parent is
     a hit if it contains it (catches evidence split across two children).

Writes eval/results/<strategy>_misses.md and appends to eval/results/summary.jsonl.

Usage:
    python score_retrieval.py --strategy top_section
    python score_retrieval.py --strategy fixed --papers 1019     # whole corpus
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import chunk_experiments as C
from text_normalize import normalize_text

MODEL = "BAAI/bge-m3"


def normalize(text: str) -> str:
    """Comparison form for quotes and chunk text: same character normalization
    as the chunker, so a normalized chunk still matches an unnormalized quote."""
    return " ".join(normalize_text(text).split()).lower()


def is_hit(chunk: dict, question: dict, evidence: str, field: str = "child_norm") -> bool:
    """A hit needs the right paper AND the evidence quote. Checking the text
    alone would also accept another paper's identical boilerplate sentence."""
    return chunk["paper_id"] == question["paper_id"] and evidence in chunk[field]


def build_index(strategy: str, docs: list) -> list:
    """One record per child: what gets embedded, what gets checked for hits."""
    index = []
    for doc, units in docs:
        for p_i, parent in enumerate(C.STRATEGIES[strategy](units)):
            parent_text = "\n\n".join(t for child in parent for _, t in child)
            for child in parent:
                text = "\n\n".join(t for _, t in child)
                index.append({
                    "paper_id": doc["id"],
                    "parent": f"{doc['id']}/{p_i}",
                    "embed_text": C.header(doc, child) + text,
                    "child_norm": normalize(text),
                    "parent_norm": normalize(parent_text),
                    "child_tokens": C.count_tokens(text),
                    "parent_tokens": C.count_tokens(parent_text),
                    "preview": " ".join(text.split())[:300],
                })
    return index


def embed(model, texts: list, cache: Path) -> np.ndarray:
    """Embeddings for texts, reusing the cache if it was made from the same texts."""
    key = hashlib.sha1((MODEL + "\x00".join(texts)).encode()).hexdigest()
    if cache.exists() and cache.with_suffix(".key").read_text() == key:
        print(f"  using cached embeddings: {cache.name}")
        return np.load(cache)
    vectors = model.encode(texts, batch_size=16, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    cache.with_suffix(".key").write_text(key)
    return vectors


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    parser = argparse.ArgumentParser(description="Score a chunking strategy on retrieval")
    parser.add_argument("--strategy", required=True, choices=list(C.STRATEGIES))
    parser.add_argument("--papers", type=int, default=400, help="papers in the index (incl. question papers)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--device", default="mps", help="mps (Mac GPU) or cpu")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--questions", default=str(root / "eval/questions.jsonl"))
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.questions)]
    all_docs = C.load_docs(Path(args.output_dir))

    # Index = every question's paper + random distractors, the same set every run
    question_papers = {q["paper_id"] for q in questions}
    docs = [d for d in all_docs if d[0]["id"] in question_papers]
    others = [d for d in all_docs if d[0]["id"] not in question_papers]
    random.Random(0).shuffle(others)
    docs += others[:max(0, args.papers - len(docs))]
    print(f"Index: {len(docs)} papers ({len(question_papers)} with questions)")

    index = build_index(args.strategy, docs)
    print(f"Strategy {args.strategy}: {len(index)} children")

    from sentence_transformers import SentenceTransformer  # slow import, so only here
    model = SentenceTransformer(MODEL, device=args.device)
    model.max_seq_length = 1024  # children are ~500 tokens + header; keeps memory bounded

    cache = Path(args.output_dir) / "embeddings" / f"{args.strategy}_{len(docs)}papers.npy"
    child_vecs = embed(model, [c["embed_text"] for c in index], cache)
    question_vecs = model.encode([q["question"] for q in questions], batch_size=16,
                                 normalize_embeddings=True, convert_to_numpy=True)

    scores = question_vecs @ child_vecs.T  # cosine similarity (vectors are normalized)

    k = args.k
    hits = {1: 0, 5: 0, 10: 0}
    parent_hit5 = 0
    mrr = 0.0
    child_tok5, parent_tok5 = [], []
    by_type = defaultdict(lambda: [0, 0])
    misses = []

    for q, row in zip(questions, scores):
        top = np.argsort(-row)[:k]
        evidence = normalize(q["evidence_quote"])
        rank = next((r for r, i in enumerate(top, 1) if is_hit(index[i], q, evidence)), None)
        for cutoff in hits:
            hits[cutoff] += rank is not None and rank <= cutoff
        mrr += 1 / rank if rank else 0

        top5 = [index[i] for i in top[:5]]
        parents5 = {c["parent"]: c for c in top5}  # unique parents, as the LLM would get them
        parent_hit5 += any(is_hit(c, q, evidence, "parent_norm") for c in parents5.values())
        child_tok5.append(sum(c["child_tokens"] for c in top5))
        parent_tok5.append(sum(c["parent_tokens"] for c in parents5.values()))

        by_type[q["section_type"]][0] += rank is not None and rank <= 5
        by_type[q["section_type"]][1] += 1
        if rank is None or rank > 5:
            misses.append((q, rank, top5[:3]))

    n = len(questions)
    summary = {
        "strategy": args.strategy, "papers": len(docs), "children": len(index), "questions": n,
        "hit@1": hits[1] / n, "hit@5": hits[5] / n, "hit@10": hits[10] / n, "mrr@10": mrr / n,
        "parent_hit@5": parent_hit5 / n,
        "child_tokens_top5": float(np.median(child_tok5)), "parent_tokens_top5": float(np.median(parent_tok5)),
        "hit@5_by_section": {t: h / m for t, (h, m) in by_type.items()},
        "run": datetime.now().isoformat(timespec="seconds"),
    }

    print(f"\n== {args.strategy} ({n} questions, {len(docs)} papers, {len(index)} children) ==")
    print(f"  child  Hit@1 {summary['hit@1']:.0%}  Hit@5 {summary['hit@5']:.0%}  "
          f"Hit@10 {summary['hit@10']:.0%}  MRR@10 {summary['mrr@10']:.3f}")
    print(f"  parent Hit@5 {summary['parent_hit@5']:.0%}")
    print(f"  tokens in top 5 (median): children {summary['child_tokens_top5']:.0f}, "
          f"their parents {summary['parent_tokens_top5']:.0f}")
    print("  Hit@5 by section: " + "  ".join(f"{t} {v:.0%}" for t, v in summary["hit@5_by_section"].items()))

    results = root / "eval/results"
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")

    lines = [f"# Misses: {args.strategy} (evidence not in the top 5 children)\n"]
    for q, rank, top3 in misses:
        lines.append(f"\n---\n\n## {q['question']}\n\n"
                     f"*Rank of evidence:* {rank or f'not in top {k}'} · *{q['section']}*\n\n"
                     f"**Evidence:** > {q['evidence_quote']}\n\n**Retrieved instead:**\n")
        for c in top3:
            lines.append(f"\n- `{c['paper_id']}` {c['preview']}…\n")
    (results / f"{args.strategy}_misses.md").write_text("".join(lines))
    print(f"\nMisses: {results / (args.strategy + '_misses.md')}  ({len(misses)} questions)")
