"""
Converts parsed Europe PMC articles into GraphRAG-ready documents.

GraphRAG pipelines (Microsoft GraphRAG and similar) expect one clean text
document per record, with a stable id and light metadata for citation —
not deeply nested JSON. This module produces that shape:

    {
      "id": "PMC13149192",
      "pmid": "42112338",
      "pmcid": "PMC13149192",
      "doi": "10.3389/fimmu.2026.1774072",
      "title": "...",
      "authors": ["Wang X", ...],
      "journal": "Frontiers in Immunology",
      "year": 2026,
      "keywords": [...],
      "mesh_headings": [...],
      "source_url": "https://europepmc.org/article/MED/42112338",
      "abstract": "...",
      "sections": [{"heading": "Introduction", "text": "..."}, ...],
      "text": "<title>\\n\\n<abstract>\\n\\n<full text>"   # single field most GraphRAG loaders want
    }

Only articles with retrieved full text are emitted — GraphRAG needs actual
body text to build a graph from; abstract-only records add little.
"""

import json
from typing import Dict, List, Optional


def to_graphrag_doc(article: Dict) -> Optional[Dict]:
    """Convert one parsed article (from EuropePMCIngestion.parse_article) into
    a GraphRAG-ready document. Returns None if no full text was retrieved.
    """
    if not article.get("availability", {}).get("has_full_text"):
        return None

    basic = article["basic_info"]
    pub = article["publication"]
    full_text = article.get("full_text", {})

    raw_sections = full_text.get("sections") or []
    if isinstance(raw_sections, dict):
        # Older parser output: {heading: text}, with nested sections duplicated
        sections = [{"heading": h, "text": t} for h, t in raw_sections.items()]
    else:
        sections = [
            {"heading": s["heading"], "path": s["path"], "paragraphs": s["paragraphs"],
             "paragraph_types": s.get("paragraph_types") or ["text"] * len(s["paragraphs"]),
             "text": "\n\n".join(s["paragraphs"])}
            for s in raw_sections
        ]

    # full_text["text"] already starts with the abstract when the XML has one;
    # add the abstract separately only when it doesn't, so it appears once
    body = full_text.get("text") or ""
    abstract = article.get("abstract") or ""
    text_parts = [basic.get("title") or ""]
    if abstract and not body.startswith(abstract):
        text_parts.append(abstract)
    if body:
        text_parts.append(body)

    doc_id = basic.get("pmcid") or basic.get("pmid") or basic.get("doi")
    if not doc_id:
        return None

    return {
        "id": doc_id,
        "pmid": basic.get("pmid"),
        "pmcid": basic.get("pmcid"),
        "doi": basic.get("doi"),
        "title": basic.get("title"),
        "authors": article.get("authors", []),
        "journal": pub.get("journal"),
        "year": pub.get("year"),
        "keywords": article.get("keywords", []),
        "mesh_headings": article.get("mesh_headings", []),
        "source_url": f"https://europepmc.org/article/MED/{basic['pmid']}" if basic.get("pmid") else None,
        "abstract": article.get("abstract"),
        "sections": sections,
        "text": "\n\n".join(p for p in text_parts if p),
    }


def export_graphrag_jsonl(articles: List[Dict], output_file: str) -> int:
    """Write GraphRAG-ready documents (one JSON object per line) for every
    article in `articles` that has full text.

    Args:
        articles: List of parsed articles
        output_file: Path to write the .jsonl file to

    Returns:
        Number of documents written
    """
    docs = [to_graphrag_doc(a) for a in articles]
    docs = [d for d in docs if d]

    with open(output_file, "w") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")

    return len(docs)
