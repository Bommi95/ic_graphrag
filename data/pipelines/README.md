# Europe PMC Ingestion Pipeline

A Python ingestion pipeline for searching and structuring biomedical literature metadata from the Europe PMC API.

## Overview

This pipeline automates the process of:
- Searching the Europe PMC API for papers matching a query
- Fetching article metadata (title, authors, journal, DOI, keywords, MeSH headings)
- Parsing and structuring data into clean JSON format
- Batch exporting results for downstream processing

## Features

- **Full API Integration** - Search PubMed and Europe PMC article database
- **Rich Metadata** - Authors, publication details, keywords, MeSH headings, grant information
- **Structured JSON Output** - Clean, queryable JSON for downstream analysis
- **Batch Processing** - Handle large result sets with pagination
- **Configurable Delays** - Respectful API usage with configurable request delays
- **Error Handling** - Graceful handling of API errors and missing data
- **Availability Tracking** - Notes which articles are in PubMed Central, Europe PMC, or open access

## Installation

From the repo root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

```python
from europepmc import EuropePMCIngestion

# Initialize pipeline
pipeline = EuropePMCIngestion()

# Ingest papers
articles = pipeline.ingest_papers(
    query='"interstitial cystitis" OR "bladder pain syndrome"',
    output_file="output.json",
    max_results=100
)
```

## Usage Examples

See `example_usage.py` for detailed examples including:
- Basic search with full metadata
- Quick searches without metadata
- Custom processing of results
- Extracting specific fields

Run examples:
```bash
python example_usage.py
```

## Full-corpus pipeline

```bash
# 1. Ingest every result for a query in resumable batches of 100
python batch_runner.py "interstitial cystitis" output/interstitial_cystitis

# 2. Refresh the metadata cache (_core_records.jsonl) and process anything missed
python batch_runner.py "interstitial cystitis" output/interstitial_cystitis --backfill

# 3. Build the paper catalog (papers.jsonl) from the cache
python catalog.py output/interstitial_cystitis

# 4. Tally MeSH headings, qualifiers and keywords (mesh_tally.json)
python mesh_tally.py output/interstitial_cystitis
```

## Configuration

Settings are constructor arguments, not a config file: `EuropePMCIngestion(delay=0.5)` sets the pause between API requests, and `BatchJob(..., batch_size=100)` the batch size. Search results are requested with `resultType=core`, so abstracts, MeSH headings, keywords and grants come back without per-paper calls.

## API Output Structure

Each ingested article contains metadata available from Europe PMC:

```json
{
  "basic_info": {
    "pmcid": "string or null",
    "pmid": "string",
    "doi": "string",
    "title": "string"
  },
  "publication": {
    "journal": "string",
    "year": "integer",
    "volume": "string",
    "issue": "string or null",
    "pages": "string"
  },
  "authors": ["string"],
  "abstract": "string or null",
  "keywords": ["string"],
  "mesh_headings": [
    {
      "descriptor": "string",
      "qualifier": "string or null"
    }
  ],
  "full_text": {
    "sections": {
      "Introduction": "string",
      "Methods": "string",
      "...": "one entry per article section"
    },
    "text": "string - full concatenated article text"
  },
  "availability": {
    "in_pmc": "boolean",
    "in_epmc": "boolean",
    "has_pdf": "boolean",
    "open_access": "boolean",
    "has_full_text": "boolean - true when full_text.text was retrieved"
  },
  "grant_list": [
    {
      "agency": "string",
      "country": "string",
      "grant_id": "string"
    }
  ],
  "metadata": {
    "ingested_at": "ISO timestamp",
    "source": "EuropePMC"
  }
}
```

### Note on Full Text

Full text is only available for the **Open Access subset** of Europe PMC (`isOpenAccess: "Y"` and a `pmcid` present), via the [`/{pmcid}/fullTextXML`](https://europepmc.org/RestfulWebService#!/Europe32PMC32Articles32RESTful32API/fullTextXML) endpoint. For non-open-access papers, `full_text.text` will be empty and `has_full_text` will be `false` — use the `doi` to access those directly from the publisher.

Set `fetch_full_text=False` in `ingest_papers()` to skip full text fetching (faster, metadata only).

## API Reference

### EuropePMCIngestion

#### `__init__(delay: float = 0.5)`
Initialize the pipeline with optional request delay.

#### `search_papers(query: str, page_size: int = 100, max_results: Optional[int] = None) -> List[Dict]`
Search for papers on Europe PMC.

#### `fetch_full_metadata(pmid: str) -> Optional[Dict]`
Fetch full metadata for a specific paper.

#### `fetch_full_text_xml(article_id: str) -> Optional[Dict]`
Fetch and parse full text XML for an open-access paper. `article_id` must be a PMCID (e.g. `"PMC13149192"`). Returns `None` if not available (not open access, or not in PMC).

#### `parse_article(search_result: Dict, full_metadata: Optional[Dict] = None, full_text: Optional[Dict] = None) -> Dict`
Parse article data into structured format, optionally embedding full text.

#### `ingest_papers(query: str, output_file: Optional[str] = None, fetch_full: bool = True, fetch_full_text: bool = True, max_results: Optional[int] = None) -> List[Dict]`
Complete ingestion pipeline: search, fetch metadata, fetch full text (for open-access papers), and parse papers.

## Performance Notes

- **With full metadata** (~2-3 sec per paper): More complete data including MeSH headings, grants, affiliations
- **With full text** (adds ~1-2 sec per open-access paper): Complete article sections and text
- **Metadata only** (`fetch_full=False, fetch_full_text=False`, ~0.1 sec per paper): Fast search-only results
- Default request delay is 0.5 seconds to respect API rate limits
- Only a fraction of papers are open access — most will have `has_full_text: false`

## Batch Ingestion for GraphRAG

For large queries (thousands of results), use `batch_runner.py` instead of `ingest_papers()` directly. It processes results in batches of 100 (one API page), persists progress to disk, and is safe to stop and resume at any time.

```bash
python batch_runner.py "<query>" <output_dir> [max_batches]
```

```bash
# Process 5 batches (500 papers) of "interstitial cystitis"
python batch_runner.py "interstitial cystitis" output/interstitial_cystitis 5

# Run again later (same command) to continue from where it left off
python batch_runner.py "interstitial cystitis" output/interstitial_cystitis 5

# Omit max_batches to run until the query is fully exhausted
python batch_runner.py "interstitial cystitis" output/interstitial_cystitis
```

Each run writes into `<output_dir>/`:
- `raw/batch_0001.json`, `batch_0002.json`, ... — full parsed metadata for every article in that batch (open access or not)
- `graphrag/batch_0001.jsonl`, ... — GraphRAG-ready documents, **only for articles with full text retrieved**
- `corpus.jsonl` — all `graphrag/*.jsonl` batches merged into one file (rewritten after each run)
- `_state.json` — cursor position, running totals, and a dedup list; this is what makes resuming possible. Don't edit it by hand.

Uses cursor-based pagination (`search_page()` in `europepmc.py`), not page-number pagination, so it scales past Europe PMC's ~2,000-record limit on `pageNum`. A small number of duplicate records at page boundaries (a Solr tie-breaking quirk) are automatically detected and skipped via the pmid list in `_state.json`.

### GraphRAG document format

Each line of `corpus.jsonl` is one document, shaped for GraphRAG ingestion (see `graphrag_export.py`):

```json
{
  "id": "PMC13149192",
  "pmid": "42112338",
  "pmcid": "PMC13149192",
  "doi": "10.3389/fimmu.2026.1774072",
  "title": "Signaling pathways related to interstitial cystitis",
  "authors": ["Wang X", "..."],
  "journal": "Frontiers in Immunology",
  "year": 2026,
  "keywords": ["..."],
  "mesh_headings": [{"descriptor": "...", "qualifier": "..."}],
  "source_url": "https://europepmc.org/article/MED/42112338",
  "abstract": "string",
  "sections": [{"heading": "Introduction", "text": "..."}, {"heading": "Methods", "text": "..."}],
  "text": "title + abstract + full body, concatenated — feed this field to most GraphRAG loaders"
}
```

- `text` is the single field most GraphRAG pipelines (e.g. Microsoft GraphRAG) want per document — it does its own chunking and entity extraction.
- `sections` is kept alongside for pipelines that want section-aware chunking (e.g. scoping entity extraction to "Results" vs "Methods").
- Metadata fields (`title`, `authors`, `journal`, `year`, `source_url`) support citation/provenance in the resulting graph.
- Only articles with retrieved full text are included — abstract-only records aren't emitted, since GraphRAG needs body text to build a meaningful graph.

## Error Handling

The pipeline gracefully handles:
- Missing fields in API responses
- Failed metadata fetches (continues with partial data)
- Network errors (raised for user handling)
- Invalid API responses

## Europe PMC API Documentation

https://europepmc.org/tools/webservices

## License

MIT
