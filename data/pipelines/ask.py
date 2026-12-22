"""
Plain-RAG question answering over the Neo4j document layer (the baseline):

  1. Search chunks, by --mode:
       vector   chunk_vec index, BGE-M3 embeddings: matches meaning
       keyword  chunk_ft index, Lucene BM25: matches exact words ("ATP2A2")
       hybrid   both, merged with Reciprocal Rank Fusion (default)
  2. Keep at most MAX_PER_PAPER chunks per paper, TOP_K in total.
  3. Expand each hit to its parent section for context.
  4. An OpenAI model answers only from those sections, citing [n].

Usage:
    python ask.py                                   # interactive: type questions
    python ask.py "What are the side effects of pentosan?"
    python ask.py --mode keyword "..."              # compare search modes
    python ask.py --no-answer "..."                 # retrieval only, no LLM call
"""

import argparse
import os
import re
import textwrap
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

from check_neo4j import load_env
from text_normalize import normalize_text

MODEL = "BAAI/bge-m3"
TOP_K = 5            # sources given to the LLM
CANDIDATES = 50      # chunks taken from each search before merging
MAX_PER_PAPER = 2
RRF_K = 60           # standard Reciprocal Rank Fusion constant

# Each search returns chunk ids in rank order. (db.index.vector.queryNodes is
# deprecated in favor of Cypher's SEARCH clause, but still works.)
VECTOR_SEARCH = """
CALL db.index.vector.queryNodes('chunk_vec', $candidates, $vector) YIELD node, score
RETURN node.id AS chunk_id ORDER BY score DESC
"""
KEYWORD_SEARCH = """
CALL db.index.fulltext.queryNodes('chunk_ft', $query, {limit: $candidates}) YIELD node, score
RETURN node.id AS chunk_id ORDER BY score DESC
"""
DETAILS = """
UNWIND $ids AS id
MATCH (c:Chunk {id: id})-[:CHILD_OF]->(pc:ParentChunk)<-[:HAS_PARENT]-(p:Paper)
RETURN c.id AS chunk_id, c.raw_text AS chunk, c.section AS section,
       pc.id AS parent_id, pc.text AS parent_text, pc.section AS parent_section,
       p.title AS title, p.year AS year, p.article_types AS types, p.pmcid AS pmcid
"""

# Characters with a special meaning in Lucene query syntax
LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')

PROMPT = """Answer the question using ONLY the numbered sources below, which are \
sections of research papers on interstitial cystitis / bladder pain syndrome.

- Cite sources as [1], [2] after each claim they support.
- Distinguish findings (Results), interpretations (Discussion) and background.
- If the sources do not answer the question, say so instead of guessing.
- Be concise.

Question: {question}

Sources:
{sources}"""


def vector_ranking(driver, model, question: str) -> list:
    vector = model.encode(question, normalize_embeddings=True).tolist()
    return [r["chunk_id"] for r in driver.execute_query(VECTOR_SEARCH, candidates=CANDIDATES, vector=vector).records]


def keyword_ranking(driver, question: str) -> list:
    # Escape Lucene operators, so "IC/BPS" or "?" are searched as text, not syntax.
    # Words are OR-ed; BM25 weights rare words ("atp2a2") far above common ones.
    query = LUCENE_SPECIAL.sub(r"\\\1", question)
    return [r["chunk_id"] for r in driver.execute_query(KEYWORD_SEARCH, candidates=CANDIDATES, query=query).records]


def fuse(rankings: dict) -> list:
    """Reciprocal Rank Fusion: score = sum over searches of 1 / (RRF_K + rank).
    Uses only ranks, because cosine (0-1) and BM25 (unbounded) scores aren't comparable.
    Returns [(chunk_id, score, {search: rank})], best first."""
    scores, ranks = {}, {}
    for name, ids in rankings.items():
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + rank)
            ranks.setdefault(chunk_id, {})[name] = rank
    return [(cid, scores[cid], ranks[cid]) for cid in sorted(scores, key=scores.get, reverse=True)]


def retrieve(driver, model, question: str, mode: str, top_k: int = TOP_K,
             exclude_abstracts: bool = False, max_per_paper: int = MAX_PER_PAPER) -> list:
    question = normalize_text(question)
    rankings = {}
    if mode in ("vector", "hybrid"):
        rankings["vector"] = vector_ranking(driver, model, question)
    if mode in ("keyword", "hybrid"):
        rankings["keyword"] = keyword_ranking(driver, question)
    fused = fuse(rankings)

    details = {r["chunk_id"]: dict(r) for r in
               driver.execute_query(DETAILS, ids=[cid for cid, _, _ in fused]).records}
    hits, per_paper = [], {}
    for chunk_id, score, ranks in fused:
        h = details.get(chunk_id)
        if not h or per_paper.get(h["pmcid"], 0) >= max_per_paper:
            continue
        if exclude_abstracts and h["parent_id"].endswith("_ABS"):
            continue
        per_paper[h["pmcid"]] = per_paper.get(h["pmcid"], 0) + 1
        hits.append({**h, "score": score, "ranks": ranks})
        if len(hits) == top_k:
            break
    return hits


def answer(client, llm: str, question: str, hits: list) -> str:
    # One source per parent section; two hits in the same section share it
    parents = {}
    for h in hits:
        parents.setdefault(h["parent_id"], h)
    sources = "\n\n".join(
        f"[{n}] {h['title']} ({h['year']}), section: {h['parent_section']}\n{h['parent_text']}"
        for n, h in enumerate(parents.values(), 1))
    response = client.chat.completions.create(
        model=llm, messages=[{"role": "user", "content": PROMPT.format(question=question, sources=sources)}])
    citations = "\n".join(f"  [{n}] {h['title']} ({h['year']}) · {h['parent_section']} · {h['pmcid']}"
                          for n, h in enumerate(parents.values(), 1))
    return response.choices[0].message.content + "\n\nSources:\n" + citations


def show(question: str, hits: list, mode: str):
    print(f"\nRetrieved ({mode}) for: {question}")
    for n, h in enumerate(hits, 1):
        # Rank in each search, e.g. "vector #14, keyword #2" ("-" = not in that search's top CANDIDATES)
        ranks = ", ".join(f"{s} #{h['ranks'].get(s, '-')}" for s in ("vector", "keyword") if mode in (s, "hybrid"))
        print(f"\n {n}. {ranks} · {h['title'][:90]} ({h['year']}, {', '.join(h['types'] or [])})")
        print(f"    {h['section'][:100]}")
        print(textwrap.indent(textwrap.fill(" ".join(h["chunk"].split())[:300] + "…", 100), "    "))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Ask questions over the IC corpus (plain RAG)")
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    parser.add_argument("--no-answer", action="store_true", help="retrieval only, no LLM call")
    parser.add_argument("--llm", default="gpt-4o", help="OpenAI model for the answer")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    load_env(here.parents[1] / ".env")
    from sentence_transformers import SentenceTransformer
    print("Loading BGE-M3…")
    model = SentenceTransformer(MODEL, device=args.device)
    client = None if args.no_answer else OpenAI(api_key=os.environ["OPEN_AI_API_KEY"])

    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        questions = [args.question] if args.question else iter(lambda: input("\nQuestion (empty to quit): ").strip(), "")
        for question in questions:
            hits = retrieve(driver, model, question, args.mode)
            show(question, hits, args.mode)
            if client and hits:
                print("\n" + "=" * 100 + "\n" + answer(client, args.llm, question, hits))
