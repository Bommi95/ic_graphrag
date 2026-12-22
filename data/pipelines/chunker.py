"""
Chunks the corpus with the top_section strategy (chosen in chunk_experiments.py /
score_retrieval.py) and writes the files the embedding and Neo4j steps read:

  <output_dir>/parents.jsonl        one record per parent (a top-level section, or part of one)
  <output_dir>/chunks.jsonl         one record per child: what gets embedded and searched
  <output_dir>/abbreviations.jsonl  each paper's abbreviation map (abbreviations.py)

Text is character-normalized (text_normalize.py) before packing. Each child's
header lists the paper's abbreviations that appear in that child.

Structure per paper:
  - Body: parents = top-level sections, split above PARENT_MAX tokens;
    children = whole paragraphs packed up to CHILD_MAX tokens.
    Children are linked in reading order (prev_id / next_id).
  - Abstract: its own "Abstract" parent with its own children. It is not part
    of the body's reading-order chain, and is skipped when it duplicates the
    start of the body.

IDs are deterministic (<paper>_P03, <paper>_P03_C01, <paper>_ABS_C00), so a
rerun on the same input gives the same IDs and Neo4j loads stay idempotent.

Same cleaning as the experiments: noise sections dropped, repeated paragraphs
removed, retracted and non-English papers skipped.

Usage:
    python chunker.py                  # whole corpus
    python chunker.py --limit 20       # first 20 papers, for a quick look
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from catalog import clean_abstract
from chunk_experiments import CHILD_MAX, count_tokens, load_docs, pack, top_section
from abbreviations import find_abbreviations, in_text
from text_normalize import normalize_text


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def make_header(doc: dict, paper: dict, sections: list, acronyms: dict) -> str:
    """Context prefixed to every child before embedding and extraction.
    The Acronyms line lists only the paper's abbreviations used in this child."""
    types = ", ".join(paper.get("article_types") or []) or "article"
    lines = [f"[Title: {normalize_text(doc['title'])}]",
             f"[Year: {doc.get('year')} | Type: {types}]",
             f"[Section: {' | '.join(sections)}]"]
    if acronyms:
        lines.append("[Acronyms: " + "; ".join(f"{sf}={lf}" for sf, lf in acronyms.items()) + "]")
    return "\n".join(lines) + "\n---\n"


def abstract_units(doc: dict, body_units: list) -> list:
    """The abstract as [(["Abstract"], paragraph)], or [] when it is missing or
    duplicates the start of the body (some papers' "abstract" is their opening paragraph)."""
    abstract = normalize_text(clean_abstract(doc.get("abstract")))
    if not abstract:
        return []
    body = normalize(" ".join(t for _, t in body_units[:3]))
    if normalize(abstract)[:150] in body:
        return []
    return [(["Abstract"], p) for p in abstract.split("\n") if p.strip()]


def chunk_paper(doc: dict, units: list, paper: dict) -> tuple:
    """(parents, children, abbreviations) for one paper."""
    # Normalize before packing, so token counts and size limits apply to the final text
    units = [([normalize_text(h) for h in path], normalize_text(text)) for path, text in units]
    paper_id = doc["id"]

    # The paper's abbreviation map, from the abstract (definitions often appear
    # there first) and the body. Detected once per paper, used per child.
    abstract_text = normalize_text(clean_abstract(doc.get("abstract")) or "")
    abbreviations = find_abbreviations(abstract_text.split("\n") + [t for _, t in units])
    common = {"paper_id": paper_id, "pmcid": doc.get("pmcid"), "pmid": doc.get("pmid"),
              "year": doc.get("year"), "article_types": paper.get("article_types") or []}
    parents, children = [], []

    def add(parent_id: str, parent_children: list, position: int):
        parent_text = "\n\n".join(t for child in parent_children for _, t in child)
        child_ids = []
        for c_i, child in enumerate(parent_children):
            sections = list(dict.fromkeys(" > ".join(path) for path, _ in child))
            raw_text = "\n\n".join(t for _, t in child)
            acronyms = in_text(abbreviations, raw_text)
            child_id = f"{parent_id}_C{c_i:02d}"
            child_ids.append(child_id)
            children.append({
                "chunk_id": child_id, "parent_id": parent_id, **common,
                "section": " | ".join(sections),
                "position": c_i,
                "text": make_header(doc, paper, sections, acronyms) + raw_text,
                "raw_text": raw_text,
                "acronyms": acronyms,
                "tokens": count_tokens(raw_text),
            })
        top_heading = parent_children[0][0][0][0]  # first path element of the first piece
        parents.append({
            "parent_id": parent_id, **common,
            "section": top_heading, "position": position,
            "text": parent_text, "tokens": count_tokens(parent_text),
            "child_ids": child_ids,
        })

    # Abstract: its own parent, outside the body's reading order
    abstract = abstract_units(doc, units)
    if abstract:
        add(f"{paper_id}_ABS", pack(abstract, CHILD_MAX), position=-1)

    # Body: top_section parents, children linked in reading order
    body_start = len(children)
    for p_i, parent_children in enumerate(top_section(units)):
        add(f"{paper_id}_P{p_i:02d}", parent_children, position=p_i)
    body = children[body_start:]
    for i, child in enumerate(body):
        child["prev_id"] = body[i - 1]["chunk_id"] if i > 0 else None
        child["next_id"] = body[i + 1]["chunk_id"] if i + 1 < len(body) else None
    for child in children[:body_start]:  # abstract children: no reading-order links
        child["prev_id"] = child["next_id"] = None

    return parents, children, abbreviations


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Chunk the corpus (top_section)")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--limit", type=int, help="only the first N papers (testing)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    # Catalog records keyed by PMCID: corpus docs use the PMCID as their id,
    # while catalog ids are PMIDs (or SOURCE:id for papers without one)
    papers = {p["pmcid"]: p for p in map(json.loads, open(output_dir / "papers.jsonl")) if p.get("pmcid")}
    docs = load_docs(output_dir)
    docs.sort(key=lambda d: d[0]["id"])  # stable order in the output files
    if args.limit:
        docs = docs[:args.limit]

    stats = Counter()
    seen_ids = set()
    with open(output_dir / "parents.jsonl", "w") as f_parents, \
         open(output_dir / "chunks.jsonl", "w") as f_chunks, \
         open(output_dir / "abbreviations.jsonl", "w") as f_abbrevs:
        for doc, units in docs:
            paper = papers.get(doc.get("pmcid"), {})
            parents, children, abbreviations = chunk_paper(doc, units, paper)
            # Per-paper map, kept for entity resolution and query expansion later
            f_abbrevs.write(json.dumps({"paper_id": doc["id"], "abbreviations": abbreviations},
                                       ensure_ascii=False) + "\n")
            stats["abbreviations"] += len(abbreviations)
            stats["children_with_acronyms"] += sum(bool(c["acronyms"]) for c in children)
            for p in parents:
                f_parents.write(json.dumps(p, ensure_ascii=False) + "\n")
            for c in children:
                assert c["chunk_id"] not in seen_ids, f"duplicate chunk id {c['chunk_id']}"
                seen_ids.add(c["chunk_id"])
                f_chunks.write(json.dumps(c, ensure_ascii=False) + "\n")
            stats["papers"] += 1
            stats["parents"] += len(parents)
            stats["children"] += len(children)
            stats["with_abstract"] += any(p["parent_id"].endswith("_ABS") for p in parents)
            stats["tiny_children"] += sum(c["tokens"] < 100 for c in children)
            stats["empty_children"] += sum(not c["raw_text"].strip() for c in children)

    print(f"Papers {stats['papers']} ({stats['with_abstract']} with an Abstract parent)")
    print(f"Parents {stats['parents']}   children {stats['children']}   "
          f"tiny (<100 tokens) {stats['tiny_children']}   empty {stats['empty_children']}")
    print(f"Abbreviations {stats['abbreviations']} ({stats['abbreviations'] / max(stats['papers'], 1):.1f} per paper); "
          f"children with an Acronyms line {stats['children_with_acronyms']}")
    print(f"-> {output_dir / 'parents.jsonl'}\n-> {output_dir / 'chunks.jsonl'}\n"
          f"-> {output_dir / 'abbreviations.jsonl'}")
