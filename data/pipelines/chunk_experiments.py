"""
Compares chunking strategies on the corpus, before writing the real chunker.

Every strategy gets the same cleaned paragraphs (noise sections dropped,
retracted papers skipped, repeated paragraphs removed) and produces parents
with ~500-token children. Only the splitting differs:

  fixed              no parents; a recursive splitter over the whole paper (baseline)
  leaf_section       parent = each subsection ("Methods > Data Collection")
  top_section        parent = top-level section ("Methods"), split above
                     PARENT_MAX at subsection, then paragraph, boundaries
  paragraph_cluster  parent = ~1,300-token paragraph runs within a top-level section

Prints structural measures for each strategy and writes sample chunks from a
few papers to <output_dir>/chunk_experiments/<strategy>.md for reading.

Usage:
    python chunk_experiments.py                          # all strategies
    python chunk_experiments.py --strategy top_section   # just one
"""

import argparse
import json
import random
import re
import statistics
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHILD_MAX = 500       # target child size, tokens
PARENT_MAX = 2000     # top_section: split parents above this
CLUSTER_SIZE = 1300   # paragraph_cluster: parent size
SAMPLE_PAPERS = 10     # papers written to the sample files

NOISE_SECTIONS = re.compile(
    r"reference|acknowledg|funding|author contribution|conflict|competing|"
    r"data availability|footnote|supplementary|associated data|ethic|consent|abbreviation",
    re.I,
)

# --- Token counting -------------------------------------------------------

try:
    import tiktoken
    _encoding = tiktoken.get_encoding("o200k_base")
    TOKENIZER = "tiktoken o200k_base"

    def count_tokens(text: str) -> int:
        return len(_encoding.encode(text))
except ImportError:
    TOKENIZER = "estimate (words x 1.4); pip install tiktoken for exact counts"

    def count_tokens(text: str) -> int:
        return int(len(text.split()) * 1.4)


# Splits a single oversized paragraph at sentence, then word, boundaries
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHILD_MAX,
    chunk_overlap=0,
    length_function=count_tokens,
    separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    keep_separator="end",
)

# --- Shared cleaning ------------------------------------------------------


def clean_paragraphs(doc: dict) -> list:
    """[(section_path, paragraph)] in document order, minus noise sections
    and paragraphs repeated earlier in the same paper."""
    seen, units = set(), []
    for section in doc["sections"]:
        path = section.get("path") or []
        if any(NOISE_SECTIONS.search(p) for p in path):
            continue
        for paragraph in section["paragraphs"]:
            if paragraph in seen:
                continue
            seen.add(paragraph)
            units.append((path or ["(body)"], paragraph))
    return units


def pack(units: list, max_tokens: int) -> list:
    """Greedily pack whole paragraphs into chunks of up to max_tokens.
    A paragraph that alone exceeds the limit is split by _splitter.
    Returns [[(path, text), ...], ...]: each chunk as its pieces."""
    chunks, current, size = [], [], 0
    for path, text in units:
        pieces = [text] if count_tokens(text) <= max_tokens else _splitter.split_text(text)
        for piece in pieces:
            n = count_tokens(piece)
            if current and size + n > max_tokens:
                chunks.append(current)
                current, size = [], 0
            current.append((path, piece))
            size += n
    if current:
        chunks.append(current)
    return chunks


def group_by(units: list, key) -> list:
    """Split units into consecutive runs sharing key(path)."""
    groups = []
    for unit in units:
        if groups and key(groups[-1][-1][0]) == key(unit[0]):
            groups[-1].append(unit)
        else:
            groups.append([unit])
    return groups


# --- Strategies: each returns a list of parents, each a list of children,
# --- each child a list of (path, text) pieces --------------------------------


def fixed(units):
    text = "\n\n".join(t for _, t in units)
    return [[[(["(no section)"], chunk)]] for chunk in _splitter.split_text(text)]


def leaf_section(units):
    return [pack(group, CHILD_MAX) for group in group_by(units, lambda p: tuple(p))]


def top_section(units):
    parents = []
    for top in group_by(units, lambda p: p[0]):
        if sum(count_tokens(t) for _, t in top) <= PARENT_MAX:
            parents.append(top)
            continue
        # Too big: pack whole subsections up to PARENT_MAX; a subsection that
        # is itself too big is packed paragraph by paragraph
        current, size = [], 0
        for sub in group_by(top, lambda p: tuple(p)):
            sub_size = sum(count_tokens(t) for _, t in sub)
            if sub_size > PARENT_MAX:
                if current:
                    parents.append(current)
                    current, size = [], 0
                parents.extend([[u for u in chunk] for chunk in pack(sub, PARENT_MAX)])
                continue
            if current and size + sub_size > PARENT_MAX:
                parents.append(current)
                current, size = [], 0
            current.extend(sub)
            size += sub_size
        if current:
            parents.append(current)
    return [pack(parent, CHILD_MAX) for parent in parents]


def paragraph_cluster(units):
    parents = []
    for top in group_by(units, lambda p: p[0]):
        parents.extend(pack(top, CLUSTER_SIZE))
    return [pack(parent, CHILD_MAX) for parent in parents]


STRATEGIES = {
    "fixed": fixed,
    "leaf_section": leaf_section,
    "top_section": top_section,
    "paragraph_cluster": paragraph_cluster,
}

# --- Measures --------------------------------------------------------------

SENTENCE_END = re.compile(r"[.?!:;)\]\"'”’]\s*$")


def header(doc: dict, child: list) -> str:
    paths = list(dict.fromkeys(" > ".join(p) for p, _ in child))
    return (f"[Title: {doc['title']}]\n[Year: {doc.get('year')}]\n"
            f"[Section: {' | '.join(paths)}]\n---\n")


def percentile(values, q):
    values = sorted(values)
    return values[int(q * (len(values) - 1))] if values else 0


def paragraph_kinds(doc: dict) -> dict:
    """paragraph text -> "text", "caption" or "list_item" (from the parser)."""
    return {text: kind
            for s in doc["sections"]
            for text, kind in zip(s["paragraphs"], s.get("paragraph_types") or [])}


def evaluate(name, docs):
    children, parents, headers = [], [], []
    single_child = mid_sentence = 0
    for doc, units in docs:
        kinds = paragraph_kinds(doc)
        for parent in STRATEGIES[name](units):
            parents.append(sum(count_tokens(t) for child in parent for _, t in child))
            single_child += len(parent) == 1
            for child in parent:
                text = "\n\n".join(t for _, t in child)
                children.append(count_tokens(text))
                headers.append(count_tokens(header(doc, child)))
                # Captions and list items legitimately end without a period;
                # count only children that end on running text without one
                ends_on_prose = kinds.get(child[-1][1], "text") == "text"
                mid_sentence += ends_on_prose and not SENTENCE_END.search(text)

    n = len(children)
    print(f"\n== {name} ==")
    print(f"  parents {len(parents):6}   children {n:6}   children per paper {n / len(docs):.1f}")
    print(f"  child tokens   p10 {percentile(children, .1):4}  median {percentile(children, .5):4}  "
          f"p90 {percentile(children, .9):4}   <100: {sum(c < 100 for c in children) / n:5.1%}   "
          f">600: {sum(c > 600 for c in children) / n:5.1%}")
    if name != "fixed":
        print(f"  parent tokens  median {percentile(parents, .5):4}  p90 {percentile(parents, .9):5}  "
              f"max {max(parents):5}   >2000: {sum(p > 2000 for p in parents) / len(parents):5.1%}   "
              f"single-child parents: {single_child / len(parents):5.1%}")
    print(f"  children ending mid-sentence: {mid_sentence / n:5.1%}   "
          f"header median {statistics.median(headers):.0f} tokens "
          f"({sum(headers) / (sum(headers) + sum(children)):.0%} of all tokens)")


def write_samples(name, docs, out_dir: Path):
    lines = [f"# {name}\n"]
    for doc, units in docs[:SAMPLE_PAPERS]:
        lines.append(f"\n## {doc['title']}\n")
        for p_i, parent in enumerate(STRATEGIES[name](units)):
            lines.append(f"\n### Parent {p_i}\n")
            for c_i, child in enumerate(parent):
                text = "\n\n".join(t for _, t in child)
                lines.append(f"\n**Child {p_i}.{c_i}** ({count_tokens(text)} tokens)\n\n```\n"
                             f"{header(doc, child)}{text}\n```\n")
    (out_dir / f"{name}.md").write_text("".join(lines))


CJK = re.compile(r"[　-〿一-鿿]")


def is_english_body(doc: dict) -> bool:
    """Catalog language can say "eng" when only the abstract is English, so
    also check the body: more than 5% CJK characters means it is not English."""
    body = " ".join(p for s in doc["sections"] for p in s["paragraphs"])
    return not body or len(CJK.findall(body)) / len(body) <= 0.05


def load_docs(output_dir: Path) -> list:
    """[(doc, cleaned paragraphs)] for every non-retracted, English paper, in a
    fixed random order (so samples are random but the same every run)."""
    papers = [json.loads(line) for line in open(output_dir / "papers.jsonl")]
    excluded = {p["pmcid"] for p in papers
                if p.get("pmcid") and (p.get("retracted") or p.get("language") not in (None, "eng"))}
    docs, skipped = [], 0
    for line in open(output_dir / "corpus.jsonl"):
        doc = json.loads(line)
        if doc.get("pmcid") in excluded or not is_english_body(doc):
            skipped += 1
            continue
        docs.append((doc, clean_paragraphs(doc)))
    print(f"Skipped {skipped} papers (retracted or not English)")
    random.Random(42).shuffle(docs)
    return docs


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare chunking strategies")
    parser.add_argument("--output-dir", default=str(here / "output/ic_bps"))
    parser.add_argument("--strategy", choices=list(STRATEGIES), help="run only this strategy")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    docs = load_docs(output_dir)
    print(f"Papers: {len(docs)}   tokenizer: {TOKENIZER}")

    out_dir = output_dir / "chunk_experiments"
    out_dir.mkdir(exist_ok=True)
    for name in [args.strategy] if args.strategy else STRATEGIES:
        evaluate(name, docs)
        write_samples(name, docs, out_dir)
    print(f"\nSample chunks: {out_dir}/<strategy>.md")
