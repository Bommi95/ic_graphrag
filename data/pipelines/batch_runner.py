"""
Resumable batch ingestion job for Europe PMC, sized for large result sets.

Fetches a query's results one batch at a time (default 100 = 1 page), fully
processes each article (metadata + full text for open-access papers), and
writes:

  <output_dir>/raw/batch_0001.json       - all articles, as parsed (one file per batch)
  <output_dir>/graphrag/batch_0001.jsonl - GraphRAG-ready docs (full-text only, per batch)
  <output_dir>/_core_records.jsonl       - complete Europe PMC metadata (input for catalog.py)
  <output_dir>/xml/<PMCID>.xml           - raw full-text XML, reused on reruns
  <output_dir>/corpus.jsonl              - all graphrag batches merged, at the end

Progress is persisted to <output_dir>/_state.json (cursor position, counts),
so re-running the same command later continues where it left off instead of
re-fetching. Safe to stop at any point (Ctrl+C, or via max_batches).

Usage:
    python batch_runner.py                       # default IC/BPS query (europepmc.IC_QUERY) -> output/ic_bps
    python batch_runner.py "<query>" output/<dir> 5
    # query    output_dir    max_batches (optional; omit = run to completion)

    python batch_runner.py "<query>" output/<dir> --backfill
    # re-page the query into _core_records.jsonl, then process records missing from raw/

    python batch_runner.py --reparse
    # after a parser change: rebuild raw/, graphrag/ and corpus.jsonl from saved xml/, no API calls

Use Europe PMC field prefixes (TITLE_ABS:, KW:) in queries: without them,
open-access full text is searched too and passing mentions match.
"""

import json
import sys
from pathlib import Path
from typing import Optional

from europepmc import IC_QUERY, EuropePMCIngestion
from graphrag_export import to_graphrag_doc


def record_key(result: dict) -> str:
    """Dedup key for a search result. Preprints and some other sources have no
    PMID, so fall back to Europe PMC's own source:id rather than str(None),
    which made every PMID-less record after the first look like a duplicate."""
    if result.get("pmid"):
        return str(result["pmid"])
    return f"{result.get('source')}:{result.get('id')}"


class BatchJob:
    def __init__(self, query: str, output_dir: str, batch_size: int = 100, delay: float = 0.5):
        self.query = query
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.pipeline = EuropePMCIngestion(delay=delay)

        self.raw_dir = self.output_dir / "raw"
        self.graphrag_dir = self.output_dir / "graphrag"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.graphrag_dir.mkdir(parents=True, exist_ok=True)

        self.state_file = self.output_dir / "_state.json"
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.state_file.exists():
            with open(self.state_file) as f:
                state = json.load(f)
            if state.get("query") != self.query:
                raise ValueError(
                    f"State file at {self.state_file} was started with a different query "
                    f"({state.get('query')!r}). Use a different output_dir for this query."
                )
            return state
        return {
            "query": self.query,
            "cursor_mark": "*",
            "batches_run": 0,
            "total_processed": 0,
            "total_full_text": 0,
            "hit_count": None,
            "done": False,
            "seen_pmids": [],
        }

    def _save_state(self):
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=2)

    def run_batch(self) -> dict:
        """Fetch and process one batch of results. Returns the updated state."""
        if self.state["done"]:
            print("Job already complete.")
            return self.state

        batch_num = self.state["batches_run"] + 1
        print(f"\n=== Batch {batch_num} ===")

        page = self.pipeline.search_page(
            self.query, cursor_mark=self.state["cursor_mark"], page_size=self.batch_size
        )
        self.state["hit_count"] = page["hit_count"]

        if not page["results"]:
            self.state["done"] = True
            self._save_state()
            print("No more results. Job complete.")
            return self.state

        self._process_and_write(page["results"])

        # Advance the cursor only after the batch is safely written
        self.state["cursor_mark"] = page["next_cursor_mark"] or self.state["cursor_mark"]
        if not page["next_cursor_mark"]:
            self.state["done"] = True
        self._save_state()

        return self.state

    def _process_and_write(self, results: list, save_core_records: bool = True):
        """Process search results not seen before and write them as the next
        raw + graphrag batch. Updates counters and seen keys (caller saves state).

        Also appends each new search record to _core_records.jsonl (the full
        metadata catalog.py reads), unless the caller already wrote that file."""
        batch_num = self.state["batches_run"] + 1

        # Skip anything already processed in an earlier batch (cursor pagination
        # can repeat a couple of records at page boundaries when scores tie)
        seen = set(self.state["seen_pmids"])
        new_results = [r for r in results if record_key(r) not in seen]
        skipped = len(results) - len(new_results)
        if skipped:
            print(f"  (skipping {skipped} already-processed duplicate(s))")

        articles = []
        for i, result in enumerate(new_results, 1):
            print(f"  [{i}/{len(new_results)}] {record_key(result)}")
            articles.append(self.pipeline.process_result(result, xml_dir=self.output_dir / "xml"))
            seen.add(record_key(result))
        self.state["seen_pmids"] = sorted(seen)

        if save_core_records:
            with open(self.output_dir / "_core_records.jsonl", "a") as f:
                for result in new_results:
                    f.write(json.dumps(result) + "\n")

        # Raw batch: full metadata for every article
        raw_file = self.raw_dir / f"batch_{batch_num:04d}.json"
        with open(raw_file, "w") as f:
            json.dump(articles, f, indent=2)

        # GraphRAG batch: only articles with full text
        graphrag_file = self.graphrag_dir / f"batch_{batch_num:04d}.jsonl"
        written = 0
        with open(graphrag_file, "w") as f:
            for article in articles:
                doc = to_graphrag_doc(article)
                if doc:
                    f.write(json.dumps(doc) + "\n")
                    written += 1

        self.state["batches_run"] = batch_num
        self.state["total_processed"] += len(articles)
        self.state["total_full_text"] += written

        print(f"Batch {batch_num}: {len(articles)} processed, {written} with full text")
        print(f"  Raw:      {raw_file}")
        print(f"  GraphRAG: {graphrag_file}")

    def backfill(self, results: list):
        """Process records missed by earlier runs (e.g. from a fresh core search
        cache), as additional batches. Resumable: seen records are skipped."""
        # Older runs stored str(None) as a key for every PMID-less record
        self.state["seen_pmids"] = [k for k in self.state["seen_pmids"] if k != "None"]
        seen = set(self.state["seen_pmids"])
        missing = [r for r in results if record_key(r) not in seen]
        print(f"Backfill: {len(missing)} of {len(results)} records not yet processed")

        for start in range(0, len(missing), self.batch_size):
            print(f"\n=== Backfill batch {self.state['batches_run'] + 1} ===")
            # refresh_core_cache already wrote every record to _core_records.jsonl
            self._process_and_write(missing[start:start + self.batch_size], save_core_records=False)
            self._save_state()

    def run(self, max_batches: Optional[int] = None):
        """Run batches until the query is exhausted or max_batches is reached."""
        count = 0
        while not self.state["done"]:
            if max_batches is not None and count >= max_batches:
                remaining = (self.state["hit_count"] or 0) - self.state["total_processed"]
                print(f"\nReached max_batches={max_batches}. Stopping (resumable, ~{remaining} results left).")
                break
            self.run_batch()
            count += 1

        print("\n=== Summary ===")
        print(f"Query: {self.query}")
        print(f"Total hits available: {self.state['hit_count']}")
        print(f"Batches run: {self.state['batches_run']}")
        print(f"Total processed: {self.state['total_processed']}")
        print(f"Total with full text: {self.state['total_full_text']}")
        print(f"Done: {self.state['done']}")


def merge_graphrag_corpus(output_dir: str, merged_filename: str = "corpus.jsonl") -> int:
    """Concatenate all graphrag/batch_*.jsonl files into one corpus file.

    Args:
        output_dir: The batch job's output directory
        merged_filename: Name of the merged file, written into output_dir

    Returns:
        Total number of documents in the merged corpus
    """
    graphrag_dir = Path(output_dir) / "graphrag"
    batch_files = sorted(graphrag_dir.glob("batch_*.jsonl"))

    merged_path = Path(output_dir) / merged_filename
    count = 0
    with open(merged_path, "w") as out:
        for batch_file in batch_files:
            with open(batch_file) as f:
                for line in f:
                    if line.strip():
                        out.write(line)
                        count += 1

    print(f"Merged {len(batch_files)} batch files -> {merged_path} ({count} documents)")
    return count


def reparse_from_xml(pipeline: EuropePMCIngestion, output_dir: str):
    """Re-parse every article's full text from its saved xml/<PMCID>.xml with the
    current parser, then rewrite raw/ and graphrag/ batches. No API calls: use
    this after changing the parser. Articles without a saved XML are unchanged."""
    output_dir = Path(output_dir)
    reparsed = 0
    for raw_file in sorted((output_dir / "raw").glob("batch_*.json")):
        with open(raw_file) as f:
            articles = json.load(f)
        for article in articles:
            pmcid = article["basic_info"].get("pmcid")
            xml_path = output_dir / "xml" / f"{pmcid}.xml"
            if not pmcid or not xml_path.exists():
                continue
            parsed = pipeline._parse_full_text_xml(xml_path.read_text())
            article["full_text"] = {"sections": parsed["sections"], "text": parsed["full_text"]}
            article["abstract"] = parsed["abstract"] or article.get("abstract")
            article["availability"]["has_full_text"] = bool(parsed["full_text"])
            reparsed += 1
        with open(raw_file, "w") as f:
            json.dump(articles, f, indent=2)

        with open(output_dir / "graphrag" / f"{raw_file.stem}.jsonl", "w") as f:
            for article in articles:
                doc = to_graphrag_doc(article)
                if doc:
                    f.write(json.dumps(doc) + "\n")
    print(f"Re-parsed {reparsed} articles from saved XML")


def refresh_core_cache(pipeline: EuropePMCIngestion, query: str, output_dir: str) -> list:
    """Re-page the whole query (search results only, no full text) and save every
    record to <output_dir>/_core_records.jsonl. ~1 call per 100 records.

    This file is the complete metadata source for catalog.py, and the list of
    records to compare against when backfilling.
    """
    cache = Path(output_dir) / "_core_records.jsonl"
    tmp = cache.with_suffix(".tmp")
    records, cursor = [], "*"
    with open(tmp, "w") as f:
        while cursor:
            page = pipeline.search_page(query, cursor_mark=cursor)
            for r in page["results"]:
                f.write(json.dumps(r) + "\n")
            records.extend(page["results"])
            print(f"  {len(records)}/{page['hit_count']} records", end="\r", flush=True)
            cursor = page["next_cursor_mark"]
    tmp.rename(cache)  # only replace the old cache once the new one is complete
    print(f"\nSaved {len(records)} records -> {cache}")
    return records


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    query = args[0] if len(args) > 0 else IC_QUERY
    # A new query needs a new output_dir: _state.json refuses to mix queries
    output_dir = args[1] if len(args) > 1 else "output/ic_bps"
    # Omit the 3rd arg to run until the query is fully exhausted
    max_batches = int(args[2]) if len(args) > 2 else None

    job = BatchJob(query=query, output_dir=output_dir, batch_size=100)
    if "--reparse" in sys.argv:
        # Parser changed: rebuild full text from saved XML, no downloads
        reparse_from_xml(job.pipeline, output_dir)
    elif "--backfill" in sys.argv:
        # Refresh the core cache, then process any record not yet in raw/
        job.backfill(refresh_core_cache(job.pipeline, query, output_dir))
    else:
        job.run(max_batches=max_batches)

    merge_graphrag_corpus(output_dir)
