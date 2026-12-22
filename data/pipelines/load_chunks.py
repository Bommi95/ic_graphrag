"""
Loads the document layer into Neo4j: ParentChunk and Chunk nodes with their
BGE-M3 vectors, linked to the Paper nodes loaded by load_neo4j.py.

  (Paper)-[:HAS_PARENT]->(ParentChunk)<-[:CHILD_OF]-(Chunk)-[:NEXT]->(Chunk)

Reads parents.jsonl, chunks.jsonl (chunker.py) and embeddings/bge-m3/
(embed.py). Run load_neo4j.py first: chunks attach to existing Paper nodes,
matched by PMCID (Paper ids are PMIDs; chunk paper_ids are PMCIDs).

Idempotent and refreshable, like load_neo4j.py:
  - parents and chunks are upserted by id (MERGE + SET)
  - NEXT links are created in a second pass, after every chunk exists; each
    chunk's old NEXT link is replaced
  - every loaded node gets this run's stamp; parents/chunks no longer in the
    files are reported, and deleted only with --prune

Usage:
    python load_chunks.py              # schema + load all; report stale nodes
    python load_chunks.py --prune      # also delete stale parents/chunks
"""

import argparse
import glob
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from neo4j import GraphDatabase

from check_neo4j import load_env

SCHEMA = [
    "CREATE CONSTRAINT parent_id IF NOT EXISTS FOR (p:ParentChunk) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    # Chunks find their paper by PMCID, so that lookup needs an index
    "CREATE INDEX paper_pmcid IF NOT EXISTS FOR (p:Paper) ON (p.pmcid)",
    "CREATE INDEX chunk_year IF NOT EXISTS FOR (c:Chunk) ON (c.year)",
    # Semantic search: cosine similarity over BGE-M3's 1,024-dimension vectors
    """CREATE VECTOR INDEX chunk_vec IF NOT EXISTS FOR (c:Chunk) ON (c.embedding)
       OPTIONS {indexConfig: {`vector.dimensions`: 1024, `vector.similarity_function`: 'cosine'}}""",
    # Keyword search on the chunk content only: the header repeats the paper
    # title in every chunk, which would distort keyword ranking
    "CREATE FULLTEXT INDEX chunk_ft IF NOT EXISTS FOR (c:Chunk) ON EACH [c.raw_text]",
]

LOAD_PARENTS = """
UNWIND $rows AS row
MERGE (pc:ParentChunk {id: row.parent_id})
SET pc.paper_id = row.paper_id, pc.section = row.section, pc.position = row.position,
    pc.text = row.text, pc.tokens = row.tokens, pc.load_run = $run
WITH pc, row
MATCH (p:Paper {pmcid: row.pmcid})
MERGE (p)-[:HAS_PARENT]->(pc)
"""

LOAD_CHUNKS = """
UNWIND $rows AS row
MERGE (c:Chunk {id: row.chunk_id})
SET c.paper_id = row.paper_id, c.parent_id = row.parent_id, c.section = row.section,
    c.position = row.position, c.text = row.text, c.raw_text = row.raw_text,
    c.tokens = row.tokens, c.year = row.year, c.article_types = row.article_types,
    c.acronyms = row.acronyms, c.embedding = row.embedding, c.load_run = $run
WITH c, row
MATCH (pc:ParentChunk {id: row.parent_id})
MERGE (c)-[:CHILD_OF]->(pc)
"""

# Second pass: replace each chunk's outgoing NEXT link
LOAD_NEXT = """
UNWIND $rows AS row
MATCH (c:Chunk {id: row.chunk_id})
OPTIONAL MATCH (c)-[old:NEXT]->()
DELETE old
WITH DISTINCT c, row
WHERE row.next_id IS NOT NULL
MATCH (n:Chunk {id: row.next_id})
MERGE (c)-[:NEXT]->(n)
"""

STALE = {
    "ParentChunk": "MATCH (n:ParentChunk) WHERE n.load_run <> $run OR n.load_run IS NULL",
    "Chunk": "MATCH (n:Chunk) WHERE n.load_run <> $run OR n.load_run IS NULL",
}


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in open(path)]


def read_vectors(shard_dir: Path) -> dict:
    """chunk_id -> vector (as a plain list, which Neo4j stores as LIST<FLOAT>)."""
    vectors = {}
    for shard in sorted(glob.glob(str(shard_dir / "shard_*.npz"))):
        data = np.load(shard)
        for chunk_id, vector in zip(data["ids"], data["vectors"]):
            vectors[str(chunk_id)] = vector.tolist()
    return vectors


def in_batches(rows: list, size: int):
    for start in range(0, len(rows), size):
        yield start, rows[start:start + size]


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Load parents, chunks and vectors into Neo4j")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--prune", action="store_true", help="delete stale parents/chunks")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    parents = read_jsonl(output_dir / "parents.jsonl")
    chunks = read_jsonl(output_dir / "chunks.jsonl")
    vectors = read_vectors(output_dir / "embeddings" / "bge-m3")

    missing = [c["chunk_id"] for c in chunks if c["chunk_id"] not in vectors]
    if missing:
        raise SystemExit(f"{len(missing)} chunks have no vector (e.g. {missing[0]}): run embed.py first")
    print(f"Files: {len(parents)} parents, {len(chunks)} chunks, {len(vectors)} vectors")

    load_env(here.parents[1] / ".env")
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    run = datetime.now(timezone.utc).isoformat()

    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        for statement in SCHEMA:
            driver.execute_query(statement)
        print(f"Schema: {len(SCHEMA)} statements applied")

        # Chunks can only attach to papers that load_neo4j.py has loaded
        pmcids = list({p["pmcid"] for p in parents})
        found = driver.execute_query(
            "MATCH (p:Paper) WHERE p.pmcid IN $ids RETURN count(p) AS n", ids=pmcids).records[0]["n"]
        print(f"Papers in Neo4j for these chunks: {found}/{len(pmcids)}")
        if found < len(pmcids):
            print("  (chunks of missing papers are loaded but not linked; run load_neo4j.py first)")

        for start, batch in in_batches(parents, 500):
            driver.execute_query(LOAD_PARENTS, rows=batch, run=run)
        print(f"  loaded {len(parents)} parents")

        # Vectors make chunk rows large, so smaller batches
        for start, batch in in_batches(chunks, 200):
            rows = [{**c, "embedding": vectors[c["chunk_id"]],
                     "acronyms": [f"{sf}={lf}" for sf, lf in (c.get("acronyms") or {}).items()]}
                    for c in batch]
            driver.execute_query(LOAD_CHUNKS, rows=rows, run=run)
            print(f"  loaded {min(start + 200, len(chunks))}/{len(chunks)} chunks", end="\r")
        print()

        links = [{"chunk_id": c["chunk_id"], "next_id": c.get("next_id")} for c in chunks]
        for start, batch in in_batches(links, 1000):
            driver.execute_query(LOAD_NEXT, rows=batch)
        print(f"  NEXT links: {sum(1 for l in links if l['next_id'])}")

        for label, match in STALE.items():
            n = driver.execute_query(match + " RETURN count(n) AS n", run=run).records[0]["n"]
            print(f"Stale {label} nodes (no longer in the files): {n}")
            if n and args.prune:
                driver.execute_query(match + " DETACH DELETE n", run=run)
                print(f"  deleted {n}")

        print("Graph now contains:")
        for query, label in [("MATCH (n:ParentChunk) RETURN count(n) AS n", "ParentChunk"),
                             ("MATCH (n:Chunk) RETURN count(n) AS n", "Chunk"),
                             ("MATCH ()-[r:NEXT]->() RETURN count(r) AS n", "NEXT links"),
                             ("MATCH (:Paper)-[r:HAS_PARENT]->() RETURN count(r) AS n", "HAS_PARENT links")]:
            print(f"  {label:17} {driver.execute_query(query).records[0]['n']}")
