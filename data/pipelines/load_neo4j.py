"""
Loads the paper catalog (papers.jsonl) into Neo4j as the metadata graph:
Paper, Author, Journal, MeshTerm and Chemical nodes and their relationships.

Idempotent and refreshable: every run upserts the whole catalog.
  - Papers are matched by id (MERGE) and their properties overwritten (SET),
    so new papers are added and changed ones updated, never duplicated.
  - Each paper's metadata relationships (WRITTEN_BY, PUBLISHED_IN, HAS_MESH,
    MENTIONS_CHEMICAL) are deleted and recreated, so corrections upstream
    (e.g. changed MeSH tags) don't leave stale links behind. Other
    relationship types (chunks, extracted facts added later) are not touched.
  - Every loaded paper gets this run's stamp (load_run). Papers without it are
    no longer in the catalog: they are reported, and deleted only with --prune.
    Authors, journals, MeSH terms and chemicals left without papers (orphans)
    are handled the same way.

Patents are not loaded.

Usage:
    python load_neo4j.py                # schema + upsert all papers; report stale/orphans
    python load_neo4j.py --limit 200    # first 200 papers only, for testing
    python load_neo4j.py --prune        # also delete stale papers and orphans
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase

from check_neo4j import load_env

SCHEMA = [
    # Uniqueness constraints: one node per key. They also create an index on
    # the key, which makes MERGE (find-or-create) fast and repeat loads safe.
    "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT author_key IF NOT EXISTS FOR (a:Author) REQUIRE a.key IS UNIQUE",
    "CREATE CONSTRAINT journal_key IF NOT EXISTS FOR (j:Journal) REQUIRE j.key IS UNIQUE",
    "CREATE CONSTRAINT mesh_name IF NOT EXISTS FOR (m:MeshTerm) REQUIRE m.name IS UNIQUE",
    "CREATE CONSTRAINT chemical_name IF NOT EXISTS FOR (c:Chemical) REQUIRE c.name IS UNIQUE",

    # Range indexes: for filters and sorting like "year >= 2015" or "most cited"
    "CREATE INDEX paper_year IF NOT EXISTS FOR (p:Paper) ON (p.year)",
    "CREATE INDEX paper_citations IF NOT EXISTS FOR (p:Paper) ON (p.citations)",

    # Full-text (Lucene) indexes: keyword search with phrases, AND/OR, fuzzy matching
    "CREATE FULLTEXT INDEX paper_ft IF NOT EXISTS FOR (p:Paper) ON EACH [p.title, p.abstract]",
    "CREATE FULLTEXT INDEX author_ft IF NOT EXISTS FOR (a:Author) ON EACH [a.name]",
]

# One query loads a whole batch of papers. UNWIND turns the list of rows into
# one row per paper; FOREACH creates each paper's links.
LOAD_BATCH = """
UNWIND $rows AS row
MERGE (p:Paper {id: row.id})
SET p += row.props, p.load_run = $run

// Replace this paper's metadata links: delete the old ones first
WITH p, row
OPTIONAL MATCH (p)-[old:WRITTEN_BY|PUBLISHED_IN|HAS_MESH|MENTIONS_CHEMICAL]->()
DELETE old

WITH DISTINCT p, row
FOREACH (a IN row.authors |
    MERGE (au:Author {key: a.key})
    SET au.name = a.name, au.orcid = a.orcid
    MERGE (p)-[w:WRITTEN_BY]->(au)
    SET w.position = a.position, w.affiliations = a.affiliations)
FOREACH (j IN row.journals |
    MERGE (jo:Journal {key: j.key})
    SET jo.title = j.title, jo.issn = j.issn
    MERGE (p)-[:PUBLISHED_IN]->(jo))
FOREACH (m IN row.mesh |
    MERGE (mt:MeshTerm {name: m.name})
    MERGE (p)-[h:HAS_MESH]->(mt)
    SET h.major = m.major, h.qualifiers = m.qualifiers)
FOREACH (c IN row.chemicals |
    MERGE (ch:Chemical {name: c.name})
    SET ch.registry_no = c.registry_no
    MERGE (p)-[:MENTIONS_CHEMICAL]->(ch))
"""

# Nodes that a refresh can leave behind, and how to recognize them
STALE_PAPERS = "MATCH (p:Paper) WHERE p.load_run <> $run OR p.load_run IS NULL"
ORPHANS = {
    "Author": "MATCH (n:Author) WHERE NOT EXISTS { (n)<-[:WRITTEN_BY]-() }",
    "Journal": "MATCH (n:Journal) WHERE NOT EXISTS { (n)<-[:PUBLISHED_IN]-() }",
    "MeshTerm": "MATCH (n:MeshTerm) WHERE NOT EXISTS { (n)<-[:HAS_MESH]-() }",
    "Chemical": "MATCH (n:Chemical) WHERE NOT EXISTS { (n)<-[:MENTIONS_CHEMICAL]-() }",
}


def create_schema(driver):
    for statement in SCHEMA:
        driver.execute_query(statement)
    print(f"Schema: {len(SCHEMA)} statements applied")


def to_row(paper: dict) -> dict:
    """Shape one catalog record for LOAD_BATCH. Neo4j properties must be
    simple values or lists of them, so nested records become nodes or lists."""
    journal = paper.get("journal") or {}
    journal_key = journal.get("issn") or journal.get("title")
    return {
        "id": paper["id"],
        "props": {
            "pmid": paper.get("pmid"),
            "pmcid": paper.get("pmcid"),
            "doi": paper.get("doi"),
            "source": paper.get("source"),
            "title": paper.get("title"),
            "abstract": paper.get("abstract"),
            "year": paper.get("year"),
            "pub_date": paper.get("pub_date"),
            "citations": paper.get("citations"),
            "article_types": paper.get("article_types") or [],
            "retracted": paper.get("retracted", False),
            "language": paper.get("language"),
            "open_access": paper.get("open_access"),
            "license": paper.get("license"),
            "has_full_text": paper.get("has_full_text"),
            "keywords": [k for k in paper.get("keywords") or [] if k],
            "grant_agencies": sorted({g["agency"] for g in paper.get("grants") or [] if g.get("agency")}),
            "source_url": paper.get("source_url"),
        },
        "authors": [
            {"key": a["key"], "name": a["name"], "orcid": a.get("orcid"),
             "position": i + 1, "affiliations": a.get("affiliations") or []}
            for i, a in enumerate(paper.get("authors") or [])
        ],
        # A list of 0 or 1, so FOREACH can skip papers without a journal
        "journals": [{"key": journal_key, "title": journal.get("title"), "issn": journal.get("issn")}]
                    if journal_key else [],
        "mesh": [
            {"name": m["descriptor"], "major": m.get("major_topic", False), "qualifiers": m.get("qualifiers") or []}
            for m in paper.get("mesh") or [] if m.get("descriptor")
        ],
        "chemicals": [
            {"name": c["name"], "registry_no": c.get("registry_no")}
            for c in paper.get("chemicals") or [] if c.get("name")
        ],
    }


def read_catalog(path: Path, limit=None) -> list:
    papers = []
    with open(path) as f:
        for line in f:
            paper = json.loads(line)
            if "patent" in (paper.get("article_types") or []):
                continue
            papers.append(paper)
            if limit and len(papers) >= limit:
                break
    return papers


def load_papers(driver, papers: list, run: str, batch_size: int = 500):
    for start in range(0, len(papers), batch_size):
        rows = [to_row(p) for p in papers[start:start + batch_size]]
        # Each execute_query is one transaction: a batch is fully applied or not at all
        driver.execute_query(LOAD_BATCH, rows=rows, run=run)
        print(f"  loaded {min(start + batch_size, len(papers))}/{len(papers)} papers")


def report_and_prune(driver, run: str, prune: bool):
    stale = driver.execute_query(STALE_PAPERS + " RETURN count(p) AS n", run=run).records[0]["n"]
    print(f"Stale papers (no longer in the catalog): {stale}")
    if stale and prune:
        driver.execute_query(STALE_PAPERS + " DETACH DELETE p", run=run)
        print(f"  deleted {stale}")

    # Orphans are checked after pruning papers, since deleting papers can create new ones
    for label, match in ORPHANS.items():
        n = driver.execute_query(match + " RETURN count(n) AS n").records[0]["n"]
        print(f"Orphan {label} nodes: {n}")
        if n and prune:
            driver.execute_query(match + " DETACH DELETE n")
            print(f"  deleted {n}")


def print_counts(driver):
    for label in ("Paper", "Author", "Journal", "MeshTerm", "Chemical"):
        n = driver.execute_query(f"MATCH (n:{label}) RETURN count(n) AS n").records[0]["n"]
        print(f"  {label:9} {n}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Load papers.jsonl into Neo4j")
    parser.add_argument("--catalog", default=str(here / "output/ic_bps/papers.jsonl"))
    parser.add_argument("--limit", type=int, help="load only the first N papers (testing)")
    parser.add_argument("--prune", action="store_true", help="delete stale papers and orphans")
    args = parser.parse_args()

    # With --limit, every paper beyond the limit would look stale, so pruning
    # would wipe most of the graph. Refuse that combination.
    if args.limit and args.prune:
        parser.error("--prune cannot be combined with --limit")

    load_env(here.parents[1] / ".env")
    auth = (os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    run = datetime.now(timezone.utc).isoformat()

    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        create_schema(driver)

        papers = read_catalog(Path(args.catalog), args.limit)
        print(f"Catalog: {len(papers)} papers to load (patents excluded)")
        load_papers(driver, papers, run)

        if args.limit:
            print("Skipping the stale/orphan report: with --limit, unloaded papers would all look stale")
        else:
            report_and_prune(driver, run, args.prune)

        print("Graph now contains:")
        print_counts(driver)
