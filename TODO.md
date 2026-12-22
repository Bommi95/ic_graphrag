# IC GraphRAG To-Do

Stages follow `docs/ARCHITECTURE.md` §9. Each step: test on a small sample, check the output, then run on everything.

## Done
- [x] Europe PMC ingestion pipeline with resumable batches (`data/pipelines/`)
- [x] Fix lite search results (`resultType=core`), `"None"` dedup key, MeSH qualifier parsing (+ `major_topic`)
- [x] Fix the query: `IC_QUERY` (IC/BPS phrases in title/abstract/keywords); expanded full-text query parked in `europepmc.py`
- [x] Fix the full-text parser: each paragraph once, with its section path; table bodies skipped
- [x] Pipeline saves raw XML (`xml/`) and `_core_records.jsonl` on every run
- [x] Fresh run → `output/ic_bps/`: 5,297 papers, 1,026 with full text (1,021 non-retracted)
- [x] `catalog.py` → `papers.jsonl`: normalized article types, `retracted` flag, cleaned titles/abstracts, ORCID, chemicals
- [x] Fix duplicated abstract in `corpus.jsonl` `text`
- [x] Tally MeSH headings, qualifiers and keywords (`mesh_tally.py` → `mesh_tally.json`)
- [x] Architecture doc (`docs/ARCHITECTURE.md`)
- [x] Local Neo4j via Docker Compose (Rancher Desktop), `.venv`, `check_neo4j.py`

## Housekeeping
- [ ] Add `langchain-text-splitters==1.1.3` (and later `tiktoken`, scispaCy) to `requirements.txt`.
- [ ] Decide: switch to `uv` (lock file, `pyproject.toml`) or stay with venv + pip.
- [ ] `ensure_ascii=False` when writing JSON, so files show "–" instead of `–` (readability only).
- [ ] Delete superseded data and scripts once confirmed: `output/_ic_bps_patched/`, `make_subset.py`, `output/interstitial_cystitis/` (5.9 GB), `recursion_demo.py`.

## Stage 1: Metadata graph
- [x] Decide: patents are not loaded (311 in the catalog); article types stay a list property on `Paper`.
- [ ] `load_neo4j.py`: constraints and indexes, then load Paper, Author, Journal, MeshTerm, Chemical and their relationships.
- [ ] Try metadata queries in Neo4j Browser (filters, facet counts, MeSH browsing).
- [ ] `/papers` endpoint.

## Stage 2: Corpus search + baseline

### Chunking strategy (done)
- [x] Compare 4 strategies (`chunk_experiments.py`) and score them on 100 generated questions (`gen_questions.py`, `score_retrieval.py`).
- [x] Decision: **`top_section`** (parent = top-level section, capped at 2,000 tokens; children ≤ ~500 tokens of whole paragraphs; no overlap). Hit@5 85%, parent Hit@5 92%. See `docs/ARCHITECTURE.md` step 3.
- [ ] Optional: re-test with a lower parent cap (e.g. 1,500) if answering context turns out too expensive.
- [ ] Optional: merge a child's tail under ~100 tokens into the previous child (7% tiny children) and re-score.

### Chunking (`chunker.py` → `chunks.jsonl`)
Scope: the 1,021 full-text, non-retracted papers. Abstract-only papers are not chunked.
- [ ] Cleaning before splitting:
  - [ ] Drop noise sections (references, acknowledgments, funding, author contributions, conflicts of interest, data availability, footnotes).
  - [ ] Skip papers with `retracted: true` in `papers.jsonl`.
  - [ ] Remove inline citation markers; prefer dropping `<xref ref-type="bibr">` in the parser (XML is saved) over regex.
  - [ ] Tag figure/table caption paragraphs in the parser and label them in chunks.
  - [ ] Drop exact repeated paragraphs within a paper.
  - [ ] Skip the abstract when it duplicates the start of the body.
  - [ ] Character normalization module (`text_normalize.py`): explicit table for dashes, quotes, spaces, µ→μ; keep ± ≥ ° and Greek letters. Use the same function for user queries.
- [ ] Acronyms: run scispaCy `AbbreviationDetector` once per paper, keep the map scoped to that paper; no find-and-replace in the text.
- [ ] Parent chunks: `top_section` (reuse `top_section()` / `pack()` from `chunk_experiments.py`).
- [ ] Child chunks: whole paragraphs packed to ~500 tokens; oversized paragraphs split with `RecursiveCharacterTextSplitter` (token-counted).
- [ ] Context header on every child: title, year, article types, section path, acronym map. Decide whether it counts toward the 500.
- [ ] Records: stable `chunk_id`, `parent_id`, `paper_id`, section path, `position`, `prev_id`/`next_id`, `text` (with header), `raw_text`, `year`, `article_types`; parents stored separately.
- [ ] Decide: abstract as its own first chunk (currently not chunked: chunks come from body sections only).
- [ ] Find out why the learning-exercise DB had 623 chunks for one article (about 5x the expected count).

### Later: parser fixes
- [ ] Lists nested inside a paragraph (`<p>…<list><list-item>…`) are joined without separators ("(NRS):Think about…", "…imagine)Think about…", e.g. PMC10061968 Methods > Assessment). In `europepmc._paragraph_text`, add a space or line break between list items. Then `python batch_runner.py --reparse`, re-chunk, re-embed, and re-check evidence quotes in `eval/questions*.jsonl` (`prune_questions.py`), since quotes containing the joined text will change.

### Later: tables and figures
The parser currently keeps only captions (label + caption + table footnotes) and drops table bodies, figure images and formulas. The raw XML is saved in `xml/`, so each item below is a parser change + `python batch_runner.py --reparse`, no downloads.
- [ ] Tables: convert `<table-wrap>` bodies (`<thead>`/`<tbody>`/`<tr>`/`<th>`/`<td>`) to Markdown tables, with the caption on top, as separate "table" chunks. Handle merged cells (`colspan`/`rowspan`) and multi-row headers. Measure first: how many tables, and how many test questions would need table content.
- [ ] Tables: decide whether table chunks are embedded with the prose or indexed separately, and whether extraction runs on them (results often live in tables).
- [ ] Figures: only captions are available as text; the image is a link (`<graphic xlink:href>`). Option: download the images from PMC and describe them with a vision-capable model. Check licenses and cost first.
- [ ] Formulas (`<disp-formula>`, ~20 in the corpus): probably keep dropping; revisit only if they matter for questions.

### Chunk checks (after every chunker change)
- [ ] Token-size distribution; flag children under ~50 and over ~800 tokens.
- [ ] Read all chunks of 5 random papers: no mid-sentence cuts; each chunk understandable with its header.
- [ ] No duplicate paragraphs, no chunks from dropped sections or retracted papers.
- [ ] Mini retrieval sandbox: BGE-M3 on ~100 papers' chunks, 3–5 real questions, read the top 5.

### Retrieval
- [ ] Write the question set: 30–50 real questions covering lookup, explanatory, cross-paper, multi-hop and counting, each with a reference answer and supporting papers (`eval/questions.jsonl`).
- [ ] Time BGE-M3 on 1,000 chunks on the Mac (MPS); confirm it on the question set (recall@10, MRR).
- [ ] Compare chunk sizes / overlap on retrieval measures.
- [ ] Decide: Lucene full-text vs. BGE-M3 sparse weights for the keyword half.
- [ ] Embed all chunks and load chunks + parents with vector and full-text indexes.
- [ ] `/search` hybrid (vector + keyword + metadata filters, RRF).
- [ ] Baseline score: plain chunk RAG on the question set.

## Stage 3: Extracted graph (pilot)
### Schema
- [ ] Draft entity and relationship types from the MeSH tally (qualifiers → TREATS, CAUSES, DIAGNOSED_BY, ADVERSE_EFFECT_OF, …); model Hunner-type IC vs. non-Hunner BPS as subtypes.
- [ ] Run LLM schema induction on ~20 sampled docs, review, then freeze the schema.
- [ ] Define the frozen schema as Pydantic models for OpenAI structured outputs.

### Acronyms
- [ ] Build a small hand-curated synonym list (IC, BPS, IC/BPS, HIC, PPS, DMSO) to check the automatic maps.

### Pilot
- [ ] Label 10–15 chunks by hand with expected entities and relationships (`eval/extraction_gold.jsonl`).
- [ ] Pilot extraction on ~50 docs with an OpenAI model; measure precision/recall, share resolved to MeSH, duplicate-node rate, and tokens per chunk (incl. prompt overhead).
- [ ] Compare chunk sizes on extraction measures (widen via parent chunk / `NEXT` links if retrieval and extraction disagree).
- [ ] Decide extraction scope: all sections vs. abstract + results + discussion.
- [ ] Choose the extraction model; check current OpenAI pricing, Batch API and prompt-caching rules.

### Entity resolution
- [ ] Load the MeSH vocabulary (NLM descriptor XML: IDs + entry terms/synonyms) and attach IDs and synonyms to the existing `MeshTerm` nodes by name. Needed because only ~51% of full-text papers have MeSH tags (non-MEDLINE journals), while the vocabulary covers every concept.
- [ ] Try scispaCy's MeSH/UMLS entity linker for mapping text mentions to MeSH IDs; check its accuracy on pilot chunks.
- [ ] Keep curated tags and text mentions as different relationships (`HAS_MESH` = indexer says the paper is *about* it; `MENTIONS` → `SAME_AS` = the text mentions it), both pointing to the same `MeshTerm` nodes.
- [ ] Use MeSH/UMLS concept IDs as node keys and store the other forms as `aliases`, so "IC", "BPS" and "interstitial cystitis" become one node.
- [ ] Run fuzzy/embedding entity resolution after extraction only as a cleanup pass, because it is weak on acronyms.

## Stage 4: GraphRAG
- [ ] Full extraction run via the OpenAI Batch API (only after the pilot passes its measures); fixed instructions first in the prompt for caching.
- [ ] VectorCypher retriever: child chunks → parent context → graph neighborhood.
- [ ] Text2Cypher retriever for counts, filters and lists (read-only user, timeout).
- [ ] Router that sends each question to the right retriever.
- [ ] Expand acronyms in the user's question and add a full-text index on `aliases`, so a search for "BPS" finds "bladder pain syndrome".
- [ ] `/ask` with citations and `mode=baseline`; compare GraphRAG vs. baseline on the question set.

## Stage 5: Deploy
- [ ] Hetzner VM, Docker Compose (neo4j, api, ui, caddy), firewall, key-only SSH.
- [ ] Nightly `neo4j-admin database dump` + off-machine copy.
