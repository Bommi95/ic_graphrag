# IC GraphRAG: Architecture

Status: draft, updated 2026-12-22. Decisions marked **Open** are not made yet.

## 1. What the system does

A GraphRAG system over the interstitial cystitis / bladder pain syndrome literature. Answers are entity- and relationship-aware: they draw on a knowledge graph of drugs, conditions, symptoms, mechanisms and findings extracted from the papers, not only on retrieved text passages.

Users query it in four ways, often combined in one query:

| Mode | Example | Served by |
|---|---|---|
| Metadata search | "RCTs on pentosan since 2015", "papers by Nickel JC", "most-cited systematic reviews" | Property filters + full-text index on titles/authors |
| Corpus search | "mast cell activation in Hunner lesions" | Hybrid retrieval over chunks (vector + keyword), with metadata filters applied |
| Graph questions | "which IC treatments have reported urinary adverse effects?", "how many RCTs studied intravesical therapies?" | Traversal and aggregation over the extracted knowledge graph |
| Question answering | "what second-line treatments are recommended and what is the evidence?" | GraphRAG retrieval (chunks + graph neighborhood) → LLM writes a cited answer |

Plain chunk retrieval (corpus search) is both a component of GraphRAG and its **baseline**: every GraphRAG change is measured against it on the same question set (section 8).

## 2. Key decision: one database, no separate metadata search engine

Neo4j Community Edition holds everything: paper metadata, MeSH/chemical/author nodes, chunk text, the extracted knowledge graph, a vector index and a full-text (Lucene) index.

Why no Elasticsearch/OpenSearch/Meilisearch for metadata:

- The catalog is ~5.3k papers. Filtering and counting them with indexed Cypher takes milliseconds.
- Metadata filters must apply *inside* corpus search ("chunks about X, only RCTs after 2015"). Keeping metadata and chunks in the same store makes that one query, not a join across two systems that must stay in sync.
- Neo4j's full-text index is Lucene, the same engine under Elasticsearch, so keyword search, phrase queries and fuzzy matching on titles and author names are available.
- It is one less service to run, back up and pay for on a single VM.

When to revisit: millions of papers, heavy faceted browsing with live counts on every click, or typo-tolerant search-as-you-type. None apply now.

## 3. Components

```
                   ┌──────────── OFFLINE (laptop, run when data changes) ─────────────────────┐
                   │                                           ┌─► 4 embed ──┐                │
 Europe PMC API ──►│ 1 ingest ──► 2 catalog ──► 3 chunk ──────┤   (BGE-M3)  ├──► 6 load      │
                   │  (done)      (done)       chunks.jsonl   └─► 5 extract ┘    into Neo4j  │
                   │              papers.jsonl                   (OpenAI)                     │
                   └────────────────────────────────────────────────────────────────┬──────────┘
                                                                           │ bolt (over SSH tunnel)
                   ┌──────────── ONLINE (one Hetzner VM, Docker Compose) ──▼──────────┐
 browser ──HTTPS──►│ caddy ──► ui ──► api (FastAPI) ──► neo4j                          │
                   │ (TLS)            │                 (Community, vector + FT idx)  │
                   │                  ├──► BGE-M3 (query embedding)                   │
                   │                  └──► OpenAI API (/ask, Text2Cypher)             │
                   └──────────────────────────────────────────────────────────────────┘
```

| Service | Role | Notes |
|---|---|---|
| `neo4j` | All data and indexes | Community Edition, free. Not exposed to the internet |
| `api` | Search, filters, graph queries, GraphRAG answers | Python/FastAPI, stateless |
| `ui` | Search page, filters, results, answer view | **Open**: Streamlit (fastest to build) vs. a JS frontend |
| `caddy` | HTTPS reverse proxy | Automatic Let's Encrypt certificates |

## 4. Offline workflow (data pipeline)

Every step reads files and writes files, so each can be rerun alone. Only step 6 touches the database. Each step is tested on a small sample, and its output checked (coverage, duplicates, sizes, a random sample read by hand), before it runs on everything.

### Step 1: Ingest (done)
`python batch_runner.py` (defaults: `IC_QUERY` → `output/ic_bps/`) writes:

| Output | Contents |
|---|---|
| `raw/batch_*.json` | Every paper, as parsed by `europepmc.py` |
| `_core_records.jsonl` | Complete Europe PMC metadata per paper |
| `xml/<PMCID>.xml` | Raw full-text XML, reused on reruns, so parser changes need only a re-parse |
| `corpus.jsonl` | Full-text papers as GraphRAG docs (`sections` with heading paths and paragraphs) |

- **Query:** `IC_QUERY` searches IC/BPS phrases in title, abstract and keywords only (`TITLE_ABS:`, `KW:`) → 5,297 papers. Field prefixes matter: an unfielded query also searches open-access full text, and the first run (`interstitial cystitis`, unquoted) returned ~15k papers, ~85% off-topic. An expanded query that includes full-text matches (~11k) is parked in `europepmc.py`; it needs a local relevance filter (distinct sentences mentioning IC, outside the reference list) before use.
- **Parser:** each paragraph is kept once, under its full section path (`["Methods", "Data Collection"]`); table bodies are skipped, captions kept.
- Known gaps: 3 full-text downloads failed with server errors (ignored).

### Step 2: Build the catalog (done): `catalog.py` → `papers.jsonl`
One clean record per paper for all 5,297 papers, built from `_core_records.jsonl` (which keeps fields `parse_article` drops):

| Field | Coverage (all / full-text) | Used for |
|---|---|---|
| title, abstract, year, first publication date | all / 4,607 abstracts | display, date filters |
| journal (title, ISSN) | ~all | filter |
| `article_types` (normalized from 109 raw publication types) | all | filter: RCT, systematic review, review, case report, … |
| `retracted` (retracted papers and retraction notices) | 5 among full-text | excluded from chunking and extraction |
| authors with ORCID and affiliations | most | author search, institution filter |
| MeSH (descriptor, qualifiers, major topic) | 4,117 / 523 of 1,026 | concept filter, browsing |
| chemicals | 2,104 | drug filter ("papers on DMSO") |
| keywords, citations, language, open access, license, `has_full_text` | all | search boost, ranking, filters |

- Titles and abstracts are cleaned of HTML/JATS markup with a tag whitelist, so text like "p<0.05" survives.
- Only ~half of the full-text papers have MeSH (open-access journals are often not MEDLINE-indexed), so MeSH cannot be the only concept layer; extraction (step 5) is needed.
- 311 patents match the query; none have full text. They stay in `papers.jsonl` but are not loaded into the graph.
- MeSH tags are missing for ~half the full-text papers because their journals are not MEDLINE-indexed (not indexing lag: coverage is ~50% in every period). Topic filters should not rely on tags alone, and entity resolution (step 5) uses the MeSH vocabulary, not the tags.

### Step 3: Chunk (done): `chunker.py` → `parents.jsonl`, `chunks.jsonl`, `abbreviations.jsonl`
Chunks serve two consumers, retrieval (step 4) and extraction (step 5), and are measured for both (section 8).

**Scope:** the 1,019 full-text papers that are not retracted and are in English (~6M tokens). Abstract-only papers are not chunked; they stay in the metadata graph.

**Abstract:** each paper's abstract becomes its own "Abstract" parent with its own children (`<paper>_ABS`, position -1), outside the body's reading-order chain. It is skipped when it duplicates the start of the body. The abstract is also stored as `Paper.abstract` (searchable via `paper_ft`).

**Structure: parent-child, `top_section` strategy (decided 2026-12-04)**

| Level | What it is | Size | Used by |
|---|---|---|---|
| Paper | The `(:Paper)` node | whole paper | metadata search, filters |
| Parent | One top-level section ("Methods", "Results", …) with all its subsections; split at subsection, then paragraph, boundaries if over 2,000 tokens | up to 2,000 tokens (median ~750) | context for answering (and possibly extraction) |
| Child | Whole paragraphs packed inside a parent; oversized paragraphs split at sentence boundaries | up to ~500 tokens | embedding, retrieval, extraction |

- A parent never crosses a top-level section boundary.
- **Why this strategy:** four strategies were scored on 100 generated questions over a 400-paper index with BGE-M3 (`chunk_experiments.py`, `score_retrieval.py`, results in `eval/results/summary.jsonl`):

  | Strategy | Hit@5 | Hit@1 | MRR@10 | Parent Hit@5 | Top-5 parent tokens |
  |---|---|---|---|---|---|
  | fixed (no sections, no parents) | 83% | 44% | 0.607 | 83% | 2,004 |
  | leaf_section (parent = subsection) | 83% | 51% | 0.641 | 90% | 2,946 |
  | paragraph_cluster (parent = ~1,300-token runs) | 84% | 47% | 0.618 | 86% | 3,624 |
  | **top_section** | **85%** | 49% | 0.633 | **92%** | 4,316 |

  Hit@5 is similar across strategies (within noise at 100 questions); `top_section` wins on parent context (evidence in the answering context for 92% of questions) with natural, capped parents. Its cost is the largest parent context; if needed, lower the parent cap or send fewer parents.
- Token counts use `tiktoken` (`o200k_base`).
- Volume (full corpus, measured): 17,870 children (mean 337 tokens), 7,536 parents (mean 800 tokens; body sections 865), of which 973 are Abstract parents.
- No overlap between children: structure-aware cuts end on paragraph boundaries, and the parent supplies surrounding context.

**Context header (prefixed to every child before embedding and extraction):**
```
[Title: {title}]
[Year: {year} | Type: {article_types}]
[Section: {section path, e.g. Results > Mast Cell Analysis}]
[Acronyms: {this paper's abbreviations that appear in this child, e.g. PPS=pentosan polysulfate sodium}]
---
{child text}
```
- The header lets a chunk read in isolation resolve "the cohort" or "PPS". It is added **on top of** the ~500-token child limit (median ~50 tokens). The Acronyms line appears only when the child uses one of the paper's abbreviations.
- **Acronyms** (`abbreviations.py`): each paper's abbreviation map is detected once per paper with our own implementation of the Schwartz & Hearst (2003) algorithm, the one scispaCy's `AbbreviationDetector` uses; scispaCy itself is not used because it requires numpy < 2, which conflicts with the embedding stack. Filters reject non-abbreviations (units like "5 μM", capitalized words like "(Sigma)", figure panels). Measured on 20 papers: ~16 abbreviations per paper, ~1% wrong long forms. Acronyms are **not** find-and-replaced in the text: that inflates tokens and distorts the original wording. The map is per paper because acronyms collide across papers (AUC = area under the curve, or acute uncomplicated cystitis). Maps are saved to `abbreviations.jsonl` for entity resolution later.

**Cleaning before splitting:**
- Drop noise sections: references, acknowledgments, funding, author contributions, conflicts of interest, data availability, footnotes, supplementary material.
- Inline citation markers are removed at parse time: JATS `<xref ref-type="bibr">` elements and superscripts made only of them, plus leftover "[, ]" / "( –)". Plain-text author-year citations not marked up in the XML remain.
- Figure and table captions are separate paragraphs typed `caption` (`paragraph_types`); table bodies and formulas are dropped. Lists are typed `list_item`. Known issue: list items nested inside a paragraph are joined without separators (see TODO).
- Drop exact repeated paragraphs within a paper (boilerplate, repeated table footnotes; ~2.8% of paragraphs).
- Character normalization (`text_normalize.py`): an explicit table maps dash, quote and space variants, invisible characters and µ→μ; meaningful symbols (± ≥ ° Greek letters, super/subscripts) are kept. Applied to chunk text, section headings and titles, and must be applied to user queries too (`ask.py` does).

**Each child record keeps:** `chunk_id` (deterministic: `<paper>_P03_C01`, or `<paper>_ABS_C00` for the abstract), `parent_id`, `paper_id`, `section` path(s), `position`, `prev_id`/`next_id`, `text` (with header), `raw_text` (without header), `acronyms`, `tokens`, and copies of `year` and `article_types` for fast filtering. Parents are stored with their own id, text, section, position and `child_ids`.

### Step 4: Embed (done): `embed.py`
- **Model: BGE-M3** (open-source, multilingual, up to 8,192 tokens, 1,024-dimension dense vectors, normalized). Embeds each child's `text` (header + content).
- Ran on CPU (~2.7 chunks/s, ~1.8 hours for 17,870 chunks): macOS 13.5 does not support PyTorch's Mac GPU backend (needs macOS 14+). `--device auto` uses the GPU after an OS upgrade.
- Resumable: vectors are saved in shards of 1,000 chunks (`embeddings/bge-m3/shard_*.npz`, 75 MB total), each with a fingerprint of its chunk texts, so re-chunking re-embeds only changed shards.
- BGE-M3 also produces sparse (lexical) weights; not used. Neo4j's Lucene full-text index provides the keyword half of hybrid search (Neo4j has no native sparse-vector index).

### Step 5: Extract: `extract.py` → `entities.jsonl`
LLM extraction of entities and relationships from each child chunk (with its header), against a fixed schema.
- **LLM: an OpenAI model.** **Open**: which one: a small, cheap model for bulk extraction, chosen by the pilot; a stronger one possibly for online answering.
- **Structured outputs:** the schema is defined as Pydantic models and passed as a JSON schema, so responses always parse and match the schema.
- **Cost:** the Batch API (asynchronous, discounted) for the offline run; the fixed instructions, schema and few-shot examples go first in the prompt so automatic prompt caching applies, with the chunk text last. Check current pricing and caching rules before the full run.
- **Schema:** seeded from the MeSH/qualifier tally (`mesh_tally.json`). Qualifiers suggest relationship types (drug therapy → TREATS, etiology/complications → CAUSES, diagnosis → DIAGNOSED_BY, adverse effects → ADVERSE_EFFECT_OF). Then LLM schema induction on ~20 sampled docs, reviewed by hand and frozen. Hunner-type IC vs. non-Hunner BPS are subtypes, since treatments differ.
- **Entity resolution:** extracted entities are linked to MeSH concepts where possible (MeSH ID as the node key, other surface forms stored as `aliases`), so "IC", "BPS" and "interstitial cystitis" become one node. Fuzzy/embedding matching runs only as a cleanup pass.
- **Provenance:** every extracted relationship records the chunk(s) it came from, so answers can cite the source passage.
- **Pilot before scale:** ~50 docs first, measured against hand-labeled chunks (section 8). The full corpus is ~6M tokens of paper text; per-chunk prompt overhead (instructions, schema, header) multiplies the input, so measure tokens per chunk in the pilot.
- **Open**: scope. Extract from all sections, or only abstract, results and discussion (introductions restate general knowledge and add many redundant edges to broad terms; results and discussion hold the papers' own findings).

### Step 6: Load (layers 1 and 2 done): `load_neo4j.py`, `load_chunks.py`
- `load_neo4j.py` loads the metadata layer from `papers.jsonl` (patents excluded); `load_chunks.py` loads parents, chunks and their vectors, linked to papers by PMCID (Paper ids are PMIDs).
- Both are idempotent: `MERGE` on ids, then `SET`. `load_neo4j.py` replaces each paper's metadata links on every run; `load_chunks.py` replaces `NEXT` links in a second pass. Every run stamps what it loaded (`load_run`); nodes no longer in the files are reported, and deleted only with `--prune`. Each script only touches its own relationship types, so they can be rerun independently.
- Run from the laptop against the VM's Neo4j through an SSH tunnel (Neo4j is never exposed publicly).

To update later: rerun steps 1–6 for new papers only. Every step works from IDs, so already-processed papers are skipped.

## 5. Data model (Neo4j)

### Graph layers

One graph, three layers built by different pipeline steps. The **`Paper` node is the backbone**: every layer attaches to it, so any fact can be traced back to the paper and the metadata it came from.

```
LAYER 1 · METADATA (the backbone)          load_neo4j.py · stage 1 · curated, no LLM
════════════════════════════════════════════════════════════════════════════════════

   (:Author) ◄── WRITTEN_BY ───┐              ┌── HAS_MESH ───────────► (:MeshTerm)
                               ├── (:Paper) ──┤
   (:Journal) ◄─ PUBLISHED_IN ─┘      │       └── MENTIONS_CHEMICAL ──► (:Chemical)
                                      │
                                      │ HAS_PARENT (one per section)
LAYER 2 · DOCUMENT                    │        chunker.py · stage 2 · exact source text
══════════════════════════════════════╪═════════════════════════════════════════════
                                      ▼
   (:ParentChunk "Abstract")   (:ParentChunk "Methods")   (:ParentChunk "Results")  …
             ▲                          ▲                          ▲
             │ CHILD_OF                 │ CHILD_OF                 │ CHILD_OF
   (:Chunk ABS_C00)            (:Chunk P01_C00) ─NEXT─► (:Chunk P01_C01) ─NEXT─► …
   not in the NEXT chain                │
                                        │ MENTIONS
LAYER 3 · KNOWLEDGE                     │     extract.py · stages 3–4 · LLM, checked
════════════════════════════════════════╪═══════════════════════════════════════════
                                        ▼
   (:Drug "pentosan polysulfate") ── TREATS {evidence_chunks, paper_count} ──► (:Condition "IC/BPS")
             │                                                                        │
             └─ SAME_AS ─► (:Chemical) in layer 1  (:MeshTerm) in layer 1 ◄─ SAME_AS ─┘
```

| Layer | Nodes | Answers | Built by | Trust |
|---|---|---|---|---|
| 1. Metadata (backbone) | `Paper`, `Author`, `Journal`, `MeshTerm`, `Chemical` | *Which papers?* Year, type, author, topic tags | `load_neo4j.py`, from `papers.jsonl` | High: curated by Europe PMC / NLM indexers |
| 2. Document | `ParentChunk` (one per top-level section, incl. "Abstract"), `Chunk` (children, ~500 tokens) | *What does the paper say?* The exact passages, searchable by vector and keyword | `chunker.py` → loader | Exact source text |
| 3. Knowledge | `Drug`, `Condition`, `Symptom`, `Mechanism`, … (schema frozen in stage 3) | *How are concepts related?* Treats, causes, adverse effect of… | `extract.py` (OpenAI) → loader | Good but checked: every relationship lists its evidence chunks |

**How the layers connect:**
- **Provenance (3 → 2 → 1):** a relationship's `evidence_chunks` point to `Chunk`s, which belong to a `ParentChunk`, which belongs to a `Paper` with its metadata. That is how answers cite sources and how evidence is filtered (e.g. "only facts backed by RCTs since 2015").
- **Shared concepts (3 → 1):** `SAME_AS` links an extracted entity ("PPS", "Elmiron") to its `MeshTerm` / `Chemical` node. Curated tags (`HAS_MESH`: the paper is *about* it) and text mentions (`MENTIONS` → `SAME_AS`: the text *mentions* it) stay separate relationships that meet at the same concept node.
- **Search entry points:** metadata search starts at layer 1; corpus search starts at layer 2 (vector/keyword index on `Chunk`), then climbs to `ParentChunk` for context; graph questions start at layer 3.

### Node and relationship properties

```
(:Paper {id, pmid, pmcid, doi, title, abstract, year, pub_date, citations,
         article_types[], retracted, language, open_access, has_full_text})
(:Author {key, name, orcid?})         (:Journal {title, issn})
(:MeshTerm {name})                    (:Chemical {name, registry_no?})
(:ParentChunk {id, paper_id, text, tokens, section, position})   // position -1 = Abstract
(:Chunk {id, paper_id, parent_id, text, raw_text, tokens, section, position, year,
         article_types[], acronyms[], embedding})   // acronyms as "SF=long form" strings

(Paper)-[:WRITTEN_BY {position}]->(Author)
(Paper)-[:PUBLISHED_IN]->(Journal)
(Paper)-[:HAS_MESH {major, qualifiers[]}]->(MeshTerm)
(Paper)-[:MENTIONS_CHEMICAL]->(Chemical)
(Paper)-[:HAS_PARENT]->(ParentChunk)
(Chunk)-[:CHILD_OF]->(ParentChunk)
(Chunk)-[:NEXT]->(Chunk)              // body reading order; abstract chunks are not in the chain

// Extracted knowledge graph (step 5). Labels and relationship types come from
// the frozen schema; these are illustrative.
(:Drug | Condition | Symptom | Mechanism | Procedure | Biomarker | ...
   {key, name, mesh_id?, aliases[]})
(Chunk)-[:MENTIONS]->(entity)
(entity)-[:TREATS | CAUSES | ADVERSE_EFFECT_OF | ... {evidence_chunks[], paper_count}]->(entity)
(entity)-[:SAME_AS]->(MeshTerm)       // links the extracted graph to the curated MeSH layer
```

The metadata graph (Paper, Author, MeshTerm, Chemical) exists from stage 1 and is already entity-aware at no LLM cost. The extracted graph adds concept-to-concept relationships, which MeSH does not record (it tags papers, not links between concepts).

Indexes:

| Index | On | Purpose |
|---|---|---|
| Uniqueness constraints | `Paper.id`, `Author.key`, `Journal.key`, `MeshTerm.name`, `Chemical.name`, `ParentChunk.id`, `Chunk.id` | Idempotent loads |
| Range | `Paper.year`, `Paper.citations`, `Paper.pmcid`, `Chunk.year` | Filters, sorting; `pmcid` links chunks to papers |
| Full-text `paper_ft` | `Paper.title`, `Paper.abstract` | Metadata keyword search |
| Full-text `author_ft` | `Author.name` | Author search with fuzzy matching |
| Full-text `chunk_ft` | `Chunk.raw_text` (without the header, which repeats the title in every chunk) | Keyword half of hybrid search |
| Vector `chunk_vec` | `Chunk.embedding` (cosine, BGE-M3 dense, 1,024 dims) | Semantic half of hybrid search |
| Full-text `entity_ft` (stage 3) | entity `name`, `aliases` | Find graph entities from a question ("BPS" → bladder pain syndrome) |

Size (measured): 17,870 chunks + 7,536 parents, vectors 75 MB, plus metadata; the extracted graph is sized after the pilot. Fits easily in the 8 GB local VM and the 16 GB server.

## 6. Online workflow (query time)

All user questions go through the same character normalization as chunk text before search.

### `GET /papers`: metadata search
Filters: `q` (title/abstract keywords), `author`, `journal`, `year_from/to`, `article_type`, `mesh`, `chemical`, `open_access`, `has_full_text`, `include_retracted`. Sort: relevance, year, citations.
Returns papers plus **facet counts** (by year, article type, top MeSH terms) so the UI can show "RCT (41) · Review (210) …". This is plain Cypher aggregation over the filtered set.

### `GET /search`: corpus search (hybrid)
Implemented in `ask.py` (`retrieve()`, `--mode vector|keyword|hybrid`); the API will wrap it.
1. Normalize the question (`text_normalize.py`) and embed it with BGE-M3.
2. Run both searches over child chunks, 50 candidates each:
   - vector: `chunk_vec` (meaning)
   - keyword: `chunk_ft`, Lucene BM25 (exact terms such as gene names); Lucene operators in the question are escaped
3. Merge the two ranked lists with Reciprocal Rank Fusion (`1 / (60 + rank)` summed; ranks only, since cosine and BM25 scores are not comparable).
4. Limit chunks per paper (`max_per_paper`; 2 by default, 6 tested better on the manual set) and return the top passages with paper metadata and matched section; each hit expands to its parent section for the answer.
5. Reranker (`--rerank`): a cross-encoder (`bge-reranker-v2-m3`) re-scores the top 30 fused candidates, reading question and chunk (with its section path) together; applied before the per-paper limit. Fixes much of the within-paper ranking problem (section 8); ~10 s per question on CPU. An LLM reranker on the top 5-10 is a possible later step for questions where intent matters.
6. **Later:** metadata filters inside search. Selective filter (e.g. "RCTs"): compute exact cosine similarity over just the filtered chunks; broad or no filter: over-fetch and filter afterwards. Use in-index filtering if the Neo4j version supports it. Note: `db.index.vector.queryNodes` is deprecated in favor of Cypher's `SEARCH` clause; switch when convenient.

### `POST /ask`: GraphRAG answers
1. **Route** the question (LLM classifier or rules):
   - open-ended / explanatory → **VectorCypher**
   - counts, lists, filters ("how many RCTs…", "which drugs…") → **Text2Cypher**
2. **VectorCypher:** hybrid `/search` finds the top child chunks; their **parent chunks** supply the surrounding context; a Cypher traversal expands from the entities those chunks mention: related entities, the relationships between them, and the evidence chunks behind those relationships.
3. **Text2Cypher:** the LLM writes a read-only Cypher query from the graph schema; the results (with their evidence chunks) become the context. Queries run as a read-only user with a timeout.
4. Send the question plus numbered passages and graph facts to the LLM with instructions to answer only from them and cite `[n]`.
5. Return the answer, citations mapped to papers and sections, and the passages and graph paths used, so users can verify.
- `mode=baseline` skips the graph steps (plain chunk RAG), for evaluation and comparison.
- **Open**: which OpenAI model to use, and whether answers stream.

### `GET /entities/{key}`
An entity's aliases, MeSH link, relationships (with paper counts and evidence passages) and the papers that mention it.

### `GET /papers/{id}`
Full metadata, MeSH, chemicals, authors, abstract and links. For open-access papers, section text and related papers (shared major MeSH terms).

## 7. Deployment (single VM)

- **Host:** Hetzner CPX42 (8 vCPU, 16 GB, 320 GB), about €25/month, in a US location.
- **Docker Compose:** `neo4j`, `api`, `ui`, `caddy`. Only Caddy publishes ports (80/443). SSH is key-only, with a firewall allowing only 22/80/443.
- **Memory split:**

  | Use | Allocation |
  |---|---|
  | Neo4j heap | 4 GB |
  | Neo4j page cache | 4 GB |
  | OS file cache (holds the Lucene vector and full-text index files) | ~6 GB |
  | API + UI, including BGE-M3 for query embedding (~2 GB) | ~2 GB |

- **Backups:** Community Edition has no online backup. A nightly cron stops Neo4j, runs `neo4j-admin database dump`, restarts it (a minute or two of downtime) and copies the dump off the machine. Hetzner snapshots before every data reload. The data can also always be rebuilt from the pipeline files.
- **Secrets:** an `.env` file on the VM (Neo4j password, OpenAI API key), never committed.
- **Development:** the same `docker-compose.yml` runs on the laptop (Rancher Desktop, 8 GB VM). Build and test locally; the VM is only for sharing.

## 8. Evaluation

Four levels. Test sets live in `eval/` and are versioned with the code.

| Level | Test set | Measures | Used in |
|---|---|---|---|
| Chunking | `chunks.jsonl` itself | See "Chunk checks" below | Splitter settings, cleaning rules, header format |
| Retrieval | Question set (below) with the relevant passages marked | Recall@10, MRR | Chunk size and overlap, hybrid weights, reranker, confirming BGE-M3 |
| Extraction | ~10–15 chunks with entities and relationships labeled by hand | Precision and recall of extracted entities and relationships; share of entities resolved to MeSH; duplicate-node rate | Schema, prompts, chunk size for extraction, extraction model |
| End-to-end | Question set | Answer correctness, citation accuracy (does the cited passage support the claim?), GraphRAG vs. `mode=baseline` | Every change to retrieval or the graph |

**Chunk checks** (run after every change to `chunker.py`):
- **Size distribution** (token-counted): most children near the target. Flag under ~50 tokens (leftover fragments, captions) and over ~800 (the splitter found no boundary).
- **Read 5 random papers' chunks:** no sentence cut mid-way; each chunk understandable on its own with its header (does the header say what "it" or "PPS" is?).
- **Duplicates:** no repeated paragraphs within a paper; no chunk from a dropped section (references, funding, …) or a retracted paper.
- **Mini retrieval sandbox:** embed the chunks of ~100 papers, run 3–5 real questions, read the top 5 chunks. If the right paper is found but the chunk cuts off where the finding is explained, revisit overlap or parent size.

**Question sets** (`eval/`): each question has a paper, an answer and an evidence quote; a hit needs the right paper AND the quote (normalized) inside the retrieved chunk.
- `questions.jsonl`: 100 questions generated by an LLM from sampled paragraphs (`gen_questions.py`), spread across section types. They reuse the passages' own terms, so they favor keyword search.
- `questions_manual.jsonl`: 18 questions written by hand from four papers, in a user's own words. Smaller but more realistic; each question is ~5.5 points, so read the misses rather than small percentage differences.

**Baseline results** (`eval_baseline.py`, full corpus in Neo4j, abstracts included; `eval/results/baseline_summary.jsonl`):

| Set | Mode | Per paper | Hit@5 | Hit@10 | MRR@10 | Parent Hit@5 | Paper Hit@5 |
|---|---|---|---|---|---|---|---|
| generated (100) | vector | 2 | 59% | 59% | 0.512 | 72% | 93% |
| generated (100) | keyword | 2 | 78% | 79% | 0.677 | 81% | 98% |
| generated (100) | hybrid | 2 | 72% | 73% | 0.639 | 79% | 94% |
| manual (18) | vector | 6 | 50% | 61% | 0.381 | 67% | 78% |
| manual (18) | keyword | 6 | 50% | 61% | 0.296 | 61% | 83% |
| manual (18) | hybrid | 6 | 61% | 78% | 0.384 | 72% | 83% |
| manual (18) | **hybrid + reranker** | **6** | **72%** | **78%** | **0.462** | **78%** | **89%** |
| generated (100) | **hybrid + reranker** | **6** | **92%** | **95%** | **0.817** | **92%** | **96%** |

**Current baseline (the bar GraphRAG must beat): hybrid search + reranker, 6 chunks per paper.** The reranker (`bge-reranker-v2-m3`, top 30 candidates) raised MRR by ~20% on both sets, at ~10 s per question on CPU (vs. ~0.2 s without).

What the results show:
- Paper-level retrieval works (Paper Hit@5 ~80–95%); picking the right chunk within a paper is the weak spot. Papers restate findings in Abstract, Results and Discussion, chunk headers repeat the title, and synonyms (SERCA2 vs. ATP2A2) defeat keyword search.
- Raising the per-paper limit from 2 to 6 raised manual-set Hit@10 from 39% to 72% (before one quote correction), but MRR stayed low: the evidence was retrieved but ranked low. The reranker fixed much of that.
- Evidence beyond rank 20 is rare (MRR@20 ≈ MRR@10), so reranking the top 30 candidates is enough; questions whose evidence is never retrieved need query rewriting or entity aliases, not deeper lists.
- Excluding abstract chunks improves scores slightly on the generated set, which only asks about body passages; abstracts stay searchable since they may serve broad user questions.
- Some misses are grading artifacts: general questions ("which neurons regulate bladder pain?") answered by other papers count as misses. One real failure (the "relatives" question) retrieved the wrong sense of "family", which points to query rewriting as a future fix.

Chunk size is judged by both retrieval and extraction measures. If they disagree, keep retrieval chunks and give extraction wider context via the parent chunk or the `NEXT` links instead of re-chunking.

## 9. Roadmap

| Stage | Delivers | Main work |
|---|---|---|
| 0 (done) | Clean data | Fixed pipeline; `IC_QUERY`; `output/ic_bps/` (5,297 papers, 1,026 full text); `papers.jsonl` |
| 1 (loaded) | Metadata graph | `load_neo4j.py` for papers/authors/journals/MeSH/chemicals; already entity-aware via MeSH, no LLM cost. `/papers` endpoint still to build |
| 2 (mostly done) | Corpus search + baseline | Done: chunking, embedding, `load_chunks.py`, hybrid search in `ask.py`, two question sets, baseline scores (section 8). Reranker added; hybrid + reranker + 6 per paper are the defaults. Remaining for the app: `/search` endpoint |
| 3 | Extracted graph (pilot) | Schema from MeSH tally + LLM induction; extraction pilot on ~50 docs with structured outputs; labeled extraction set; entity resolution to MeSH |
| 4 | GraphRAG | Full extraction (Batch API); VectorCypher + Text2Cypher + router; cited `/ask`; compare against the stage 2 baseline |
| 5 | Deploy | VM, Compose, Caddy, backups |

Each stage is usable on its own. The LLM cost sits in stage 4 and runs only after the stage 3 pilot passes its measures.

## 10. Open decisions

| Decision | Options | How to decide |
|---|---|---|
| Abstract chunks in search | keep (current) / filter out | Retrieval eval on questions that abstracts should answer; the current test sets only cover body passages |
| Reranker speed | CPU ~10 s/question; macOS upgrade (GPU) or fewer candidates | Acceptable for evaluation; matters for interactive use |
| Query rewriting | none / LLM rewrite into literature vocabulary | Misses like the "relatives" question |
| UI | Streamlit / JS frontend | Who the users are; Streamlit if mainly internal |
| OpenAI model for extraction | small/cheap model | Extraction measures on the pilot, cost per chunk |
| OpenAI model for `/ask` and Text2Cypher | **Open** | Answer quality on the question set, cost per answer |
| Extraction scope | all sections / abstract + results + discussion | Pilot: edge quality and cost |
| Entity schema | Seeded from MeSH tally | LLM induction on ~20 docs, reviewed and frozen in stage 3 |
| Who can access | public / password-protected | Users and licensing: all stored full text is open access, but licenses differ (CC BY vs. NC/ND variants), so check `license` before showing long passages publicly |
