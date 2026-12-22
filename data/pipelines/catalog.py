"""
Builds the paper catalog: one clean metadata record per paper, for every paper
the query returns (not only the ones with full text).

Reads  <output_dir>/_core_records.jsonl   (complete Europe PMC metadata, from
                                           batch_runner.py --backfill)
       <output_dir>/raw/batch_*.json      (only to know which papers have full text)
Writes <output_dir>/papers.jsonl

Usage:
    python catalog.py output/interstitial_cystitis
"""

import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

from batch_runner import record_key
from europepmc import EuropePMCIngestion

# Europe PMC mixes MEDLINE publication types ("Review") with JATS article types
# ("review-article"). Map both onto one small vocabulary for filtering.
ARTICLE_TYPES = {
    "randomized controlled trial": "rct",
    "clinical trial": "clinical_trial",
    "clinical trial, phase i": "clinical_trial",
    "clinical trial, phase ii": "clinical_trial",
    "clinical trial, phase iii": "clinical_trial",
    "clinical trial, phase iv": "clinical_trial",
    "controlled clinical trial": "clinical_trial",
    "pragmatic clinical trial": "clinical_trial",
    "clinical trial protocol": "trial_protocol",
    "observational study": "observational",
    "systematic review": "systematic_review",
    "systematic-review": "systematic_review",
    "meta-analysis": "meta_analysis",
    "network meta-analysis": "meta_analysis",
    "review": "review",
    "review-article": "review",
    "scoping review": "review",
    "case reports": "case_report",
    "case-report": "case_report",
    "practice guideline": "guideline",
    "guideline": "guideline",
    "consensus statement": "guideline",
    "editorial": "editorial",
    "comment": "comment",
    "article-commentary": "comment",
    "letter": "letter",
    "preprint": "preprint",
    "patent": "patent",
    "retracted publication": "retracted",
    "retraction of publication": "retraction_notice",
    "published erratum": "erratum",
}


# Only these tag names are stripped. A generic <[^>]+> would also eat text in
# statistics like "p<0.05 ... age >60".
_BLOCK_TAGS = r"p|sec|title|br|div"
_INLINE_TAGS = r"i|b|u|em|strong|bold|italic|sup|sub|sc|span|underline"


def clean_abstract(text):
    """Strip the HTML/JATS markup Europe PMC abstracts carry: <h4> section
    headings ("<h4>Methods</h4>..."), <title>/<p> blocks and inline <i>/<sup>."""
    if not text:
        return None
    text = re.sub(r"<title>\s*abstract\s*</title>", "", text, flags=re.I)
    # Section headings become "Methods: ..." on their own line
    text = re.sub(r"<h[1-6][^>]*>\s*(.*?)\s*</h[1-6]>\s*", r"\n\1: ", text, flags=re.I | re.S)
    text = re.sub(rf"</?(?:{_BLOCK_TAGS})(?:\s[^<>]*)?/?>", "\n", text, flags=re.I)
    text = re.sub(rf"</?(?:{_INLINE_TAGS})(?:\s[^<>]*)?>", "", text, flags=re.I)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return text or None


def clean_title(text):
    """Titles carry inline markup too, sometimes escaped twice
    ("&lt;i&gt;Anagallis&lt;/i&gt;"), so unescape before stripping tags."""
    if not text:
        return None
    text = html.unescape(text)
    text = re.sub(rf"</?(?:{_INLINE_TAGS})(?:\s[^<>]*)?>", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip() or None


def parse_authors(record):
    authors = []
    for a in record.get("authorList", {}).get("author", []):
        if a.get("collectiveName"):
            authors.append({"key": f"group:{a['collectiveName'].strip().lower()}",
                            "name": a["collectiveName"], "collective": True})
            continue
        name = a.get("fullName")
        if not name:
            continue
        author_id = a.get("authorId") or {}
        orcid = author_id.get("value") if author_id.get("type") == "ORCID" else None
        affiliations = [
            x["affiliation"]
            for x in a.get("authorAffiliationDetailsList", {}).get("authorAffiliation", [])
            if x.get("affiliation")
        ]
        authors.append({
            # Without an ORCID, authors are keyed by name, so different people
            # with the same name ("Wang X") share a node. Known limitation.
            "key": f"orcid:{orcid}" if orcid else f"name:{name.strip().lower()}",
            "name": name,
            "orcid": orcid,
            "affiliations": affiliations,
        })
    return authors


def full_text_index(output_dir: Path):
    """pmid / pmcid -> has_full_text, from the raw batches."""
    index = {}
    for raw_file in sorted((output_dir / "raw").glob("batch_*.json")):
        with open(raw_file) as f:
            for article in json.load(f):
                has_ft = article["availability"]["has_full_text"]
                for key in (article["basic_info"].get("pmid"), article["basic_info"].get("pmcid")):
                    if key:
                        index[str(key)] = index.get(str(key), False) or has_ft
    return index


def to_catalog_record(r, parser, has_full_text):
    journal = r.get("journalInfo", {})
    pub_types = r.get("pubTypeList", {}).get("pubType", [])
    # Papers typed only as "Journal Article" / "research-article" are plain articles
    article_types = sorted({ARTICLE_TYPES[p.lower()] for p in pub_types if p.lower() in ARTICLE_TYPES}) or ["article"]

    return {
        "id": record_key(r),
        "source": r.get("source"),
        "pmid": r.get("pmid"),
        "pmcid": r.get("pmcid"),
        "doi": r.get("doi"),
        "title": clean_title(r.get("title")),
        "abstract": clean_abstract(r.get("abstractText")),
        "year": int(r["pubYear"]) if r.get("pubYear") else None,
        "pub_date": r.get("firstPublicationDate"),
        "journal": {
            "title": journal.get("journal", {}).get("title"),
            "abbreviation": journal.get("journal", {}).get("medlineAbbreviation"),
            "issn": journal.get("journal", {}).get("issn") or journal.get("journal", {}).get("essn"),
            "nlm_id": journal.get("journal", {}).get("nlmid"),
            "volume": journal.get("volume"),
            "issue": journal.get("issue"),
        } if journal else None,
        "pages": r.get("pageInfo"),
        "article_types": article_types,
        # Retracted papers and retraction notices stay in the catalog but are
        # skipped by chunking and extraction: their claims must not become graph facts
        "retracted": bool({"retracted", "retraction_notice"} & set(article_types)),
        "pub_types": pub_types,
        "authors": parse_authors(r),
        "mesh": parser._parse_mesh_headings(r.get("meshHeadingList", {}).get("meshHeading", [])),
        "chemicals": [
            {"name": c["name"], "registry_no": c.get("registryNumber")}
            for c in r.get("chemicalList", {}).get("chemical", []) if c.get("name")
        ],
        "keywords": parser._parse_keywords(r.get("keywordList", {}).get("keyword", [])),
        "grants": [
            {"agency": g.get("agency"), "grant_id": g.get("grantId")}
            for g in r.get("grantsList", {}).get("grant", [])
        ],
        "citations": r.get("citedByCount", 0),
        "language": r.get("language"),
        "open_access": r.get("isOpenAccess") == "Y",
        "license": r.get("license"),
        "has_full_text": has_full_text,
        "source_url": f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
    }


def build_catalog(output_dir: str) -> Counter:
    output_dir = Path(output_dir)
    parser = EuropePMCIngestion()
    ft_index = full_text_index(output_dir)

    stats = Counter()
    seen = set()
    with open(output_dir / "_core_records.jsonl") as f_in, open(output_dir / "papers.jsonl", "w") as f_out:
        for line in f_in:
            r = json.loads(line)
            key = record_key(r)
            if key in seen:  # cursor paging can repeat a record at page boundaries
                stats["duplicates_skipped"] += 1
                continue
            seen.add(key)

            has_ft = any(ft_index.get(str(k)) for k in (r.get("pmid"), r.get("pmcid")) if k)
            rec = to_catalog_record(r, parser, has_ft)
            f_out.write(json.dumps(rec) + "\n")

            stats["papers"] += 1
            stats["with_abstract"] += bool(rec["abstract"])
            stats["with_full_text"] += has_ft
            stats["with_mesh"] += bool(rec["mesh"])
            stats["with_chemicals"] += bool(rec["chemicals"])
            for t in rec["article_types"]:
                stats[f"type:{t}"] += 1
    return stats


if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "output/interstitial_cystitis"
    stats = build_catalog(output_dir)
    for k, v in sorted(stats.items(), key=lambda kv: (kv[0].startswith("type:"), -kv[1])):
        print(f"  {v:6d}  {k}")
    print(f"-> {Path(output_dir) / 'papers.jsonl'}")
