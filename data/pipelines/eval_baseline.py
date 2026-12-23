"""
Scores the plain-RAG baseline: exactly what ask.py retrieves from Neo4j
(full corpus, per-paper limit), for each search mode, on eval/questions.jsonl.

A hit needs the question's paper AND its evidence quote:
  child hit   the evidence is inside a retrieved chunk
  parent hit  the evidence is inside the parent section given to the LLM

Results are appended to eval/results/baseline_summary.jsonl, misses written to
eval/results/baseline_<mode>_misses.md. This is the number GraphRAG must beat.

Note: the chunking experiments searched a 400-paper index; this searches all
~1,019 papers (more distractors), so the numbers are not directly comparable.

Defaults match ask.py: reranker on, 6 chunks per paper.

Usage:
    python eval_baseline.py --modes hybrid                     # the app's configuration
    python eval_baseline.py --questions ../../eval/questions_manual.jsonl
    python eval_baseline.py --no-rerank --max-per-paper 2      # older settings, for comparison
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from neo4j import GraphDatabase

from ask import MAX_PER_PAPER, MODEL, RERANKER, retrieve
from check_neo4j import load_env
from text_normalize import normalize_text

K = 10  # retrieve 10, so Hit@5 and Hit@10 come from one search


def norm(text: str) -> str:
    return " ".join(normalize_text(text or "").split()).lower()


def first_hit(hits: list, question: dict, field: str):
    """1-based rank of the first hit from the right paper containing the evidence."""
    evidence = norm(question["evidence_quote"])
    for rank, h in enumerate(hits, 1):
        if h["pmcid"] == question["paper_id"] and evidence in norm(h[field]):
            return rank
    return None


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    parser = argparse.ArgumentParser(description="Score the plain-RAG baseline")
    parser.add_argument("--modes", nargs="+", default=["vector", "keyword", "hybrid"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-abstracts", action="store_true", help="filter abstract chunks out of search")
    parser.add_argument("--max-per-paper", type=int, default=MAX_PER_PAPER, help="chunks allowed per paper in the results")
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    parser.add_argument("--questions", default=str(root / "eval/questions.jsonl"),
                        help="test set, e.g. eval/questions_manual.jsonl")
    args = parser.parse_args()

    questions = [json.loads(line) for line in open(args.questions)]
    test_set = Path(args.questions).stem
    load_env(root / ".env")
    from sentence_transformers import CrossEncoder, SentenceTransformer
    print("Loading BGE-M3…")
    model = SentenceTransformer(MODEL, device=args.device)
    reranker = None if args.no_rerank else CrossEncoder(RERANKER, device=args.device, max_length=1024)

    results_dir = root / "eval/results"
    results_dir.mkdir(parents=True, exist_ok=True)
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        for mode in args.modes:
            started = time.time()
            child_ranks, parent_hit5, paper_hit5, abstract_misses, misses = [], 0, 0, 0, []
            for i, q in enumerate(questions, 1):
                hits = retrieve(driver, model, q["question"], mode, top_k=K,
                                exclude_abstracts=args.no_abstracts, max_per_paper=args.max_per_paper,
                                reranker=reranker)
                rank = first_hit(hits, q, "chunk")
                child_ranks.append(rank)
                parent_hit5 += first_hit(hits[:5], q, "parent_text") is not None
                # Right paper anywhere in the top 5, whichever chunk
                paper_hit5 += any(h["pmcid"] == q["paper_id"] for h in hits[:5])
                if rank is None or rank > 5:
                    misses.append((q, rank, hits[:3]))
                    # A miss where the right paper's abstract was retrieved instead
                    abstract_misses += any(h["pmcid"] == q["paper_id"] and h["parent_id"].endswith("_ABS")
                                           for h in hits[:5])
                print(f"  {mode}: {i}/{len(questions)}", end="\r")

            n = len(questions)
            hit = lambda k: sum(r is not None and r <= k for r in child_ranks) / n
            summary = {
                "test_set": test_set, "mode": mode,
                "abstracts": "excluded" if args.no_abstracts else "included",
                "max_per_paper": args.max_per_paper, "rerank": not args.no_rerank, "questions": n,
                "seconds_per_question": round((time.time() - started) / n, 2),
                "hit@5": hit(5), "hit@10": hit(10),
                "mrr@10": sum(1 / r for r in child_ranks if r) / n,
                "parent_hit@5": parent_hit5 / n,
                "paper_hit@5": paper_hit5 / n,
                "misses_with_right_abstract": abstract_misses,
                "run": datetime.now().isoformat(timespec="seconds"),
            }
            with open(results_dir / "baseline_summary.jsonl", "a") as f:
                f.write(json.dumps(summary) + "\n")
            print(f"{mode:8}{'' if args.no_rerank else ' +rerank'}  {summary['seconds_per_question']}s/q  Hit@5 {summary['hit@5']:.0%}  "
                  f"Hit@10 {summary['hit@10']:.0%}  MRR {summary['mrr@10']:.3f}  "
                  f"Parent Hit@5 {summary['parent_hit@5']:.0%}  Paper Hit@5 {summary['paper_hit@5']:.0%}  "
                  f"misses with right abstract: {abstract_misses}/{len(misses)}")

            lines = [f"# Baseline misses: {mode} (evidence not in the top 5)\n"]
            for q, rank, top3 in misses:
                lines.append(f"\n---\n\n## {q['question']}\n\n*Evidence rank:* {rank or f'not in top {K}'} · "
                             f"paper `{q['paper_id']}`\n\n**Evidence:** > {q['evidence_quote']}\n\n**Retrieved instead:**\n")
                lines += [f"\n- `{h['pmcid']}` {h['title'][:80]} · {h['section'][:60]}\n" for h in top3]
            suffix = (("_no_abstracts" if args.no_abstracts else "") + ("_no_rerank" if args.no_rerank else "")
                      + ("" if args.max_per_paper == MAX_PER_PAPER else f"_pp{args.max_per_paper}")
                      + ("" if test_set == "questions" else f"_{test_set}"))
            (results_dir / f"baseline_{mode}{suffix}_misses.md").write_text("".join(lines))

    print(f"\nSummary: {results_dir / 'baseline_summary.jsonl'}")
