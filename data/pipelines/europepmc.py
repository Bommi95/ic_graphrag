import requests
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import time
import xml.etree.ElementTree as ET

# Default corpus query: IC/BPS terms in the title, abstract or author keywords.
# Fields matter: an unfielded query also searches open-access full text, so
# `interstitial cystitis` (unquoted) matched any paper containing both words
# anywhere, and even the quoted phrase matched papers mentioning IC in passing.
IC_QUERY = (
    'TITLE_ABS:"interstitial cystitis" OR TITLE_ABS:"bladder pain syndrome" '
    'OR TITLE_ABS:"painful bladder syndrome" OR TITLE_ABS:hunner '
    'OR KW:"interstitial cystitis" OR KW:"bladder pain syndrome"'
)

# Expanded query, for later: the same phrases in any field, including full text
# (~11k hits vs ~5.3k). Body-only matches are mostly passing mentions, so they
# need a local relevance filter before use (count distinct sentences outside
# the reference list, not raw pattern matches).
# IC_QUERY = (
#     '"interstitial cystitis" OR "bladder pain syndrome" OR "painful bladder syndrome" '
#     'OR "hunner lesion" OR "hunner lesions" OR "hunner ulcer"'
# )


class EuropePMCIngestion:
    """Ingestion pipeline for Europe PMC API."""

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    TIMEOUT = 30  # seconds - prevents a stalled connection (e.g. machine sleep) from hanging forever

    def __init__(self, delay: float = 0.5):
        """Initialize the ingestion pipeline.

        Args:
            delay: Delay between API requests in seconds (be respectful to the API)
        """
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "EuropePMC-Ingestion/1.0"})

    def search_page(self, query: str, cursor_mark: str = "*", page_size: int = 100) -> Dict:
        """Fetch a single page of search results using cursor-based pagination.

        Cursor-based pagination (recommended by Europe PMC for large result sets)
        works reliably past the ~2,000 record limit of pageNum-based pagination.

        Args:
            query: Search query string
            cursor_mark: Cursor from a previous call's "next_cursor_mark", or "*" for the first page
            page_size: Results per page (max 100)

        Returns:
            Dict with "results" (list) and "next_cursor_mark" (str, None when exhausted)
        """
        url = f"{self.BASE_URL}/search"
        params = {
            "query": query,
            "format": "json",
            "pageSize": min(page_size, 100),
            "cursorMark": cursor_mark,
            # "lite" (the default) omits abstractText, keywordList, meshHeadingList
            # and grantList; "core" returns them in the same single call
            "resultType": "core",
        }

        response = self.session.get(url, params=params, timeout=self.TIMEOUT)
        response.raise_for_status()
        time.sleep(self.delay)

        data = response.json()
        results = data.get("resultList", {}).get("result", [])
        next_cursor = data.get("nextCursorMark")

        # API returns the same cursor back when exhausted
        if next_cursor == cursor_mark or not results:
            next_cursor = None

        return {
            "results": results,
            "next_cursor_mark": next_cursor,
            "hit_count": data.get("hitCount", 0)
        }

    def search_papers(self, query: str, page_size: int = 100, max_results: Optional[int] = None) -> List[Dict]:
        """Search for papers on Europe PMC, auto-paging through cursor marks.

        Args:
            query: Search query string
            page_size: Results per page (max 100)
            max_results: Maximum total results to fetch (None for all)

        Returns:
            List of search results
        """
        all_results = []
        cursor = "*"

        while True:
            print(f"Fetching page (cursor={cursor[:20]}...)" if cursor != "*" else "Fetching page 1...")
            page = self.search_page(query, cursor_mark=cursor, page_size=page_size)

            if not page["results"]:
                break

            all_results.extend(page["results"])

            if max_results and len(all_results) >= max_results:
                all_results = all_results[:max_results]
                break

            if not page["next_cursor_mark"]:
                break
            cursor = page["next_cursor_mark"]

        return all_results

    def fetch_full_metadata(self, pmid: str) -> Optional[Dict]:
        """Fetch additional article metadata using PMID.

        Args:
            pmid: PubMed ID

        Returns:
            Article metadata or None if not found
        """
        url = f"{self.BASE_URL}/search"
        params = {
            "query": f"ext_id:{pmid}",
            "format": "json",
            "pageSize": 1,
            "resultType": "core",
        }

        try:
            response = self.session.get(url, params=params, timeout=self.TIMEOUT)
            response.raise_for_status()
            data = response.json()
            time.sleep(self.delay)
            results = data.get("resultList", {}).get("result", [])
            return results[0] if results else None
        except requests.RequestException as e:
            print(f"Error fetching metadata for {pmid}: {e}")
            return None

    def fetch_full_text_xml(self, article_id: str) -> Optional[Dict]:
        """Fetch full text XML for open access papers.

        Args:
            article_id: Article ID (PMID, PMCID, or DOI)

        Returns:
            Dictionary with parsed article sections, or None if not available
        """
        xml_text = self.download_full_text_xml(article_id)
        return self._parse_full_text_xml(xml_text) if xml_text else None

    def download_full_text_xml(self, article_id: str) -> Optional[str]:
        """Download the raw full text XML (JATS) for an open access paper.

        Returns:
            The XML as a string, or None if not available
        """
        url = f"{self.BASE_URL}/{article_id}/fullTextXML"

        try:
            response = self.session.get(url, timeout=self.TIMEOUT)
            if response.status_code == 404:
                return None

            response.raise_for_status()
            time.sleep(self.delay)
            return response.text
        except requests.RequestException as e:
            print(f"Could not fetch full text for {article_id}: {e}")
            return None

    def _parse_full_text_xml(self, xml_text: str) -> Dict:
        """Parse full text XML into the abstract and the body's sections.

        Each paragraph is kept exactly once, under the section it belongs to.
        Subsections are separate entries with their full heading path, e.g.
        ["Methods", "Data Collection"], so a parent section never repeats its
        children's text. Sections are a list in document order, so two
        sections with the same heading can't overwrite each other.

        Args:
            xml_text: XML content from Europe PMC

        Returns:
            {"abstract": str,
             "sections": [{"path": [...], "heading": "A > B", "paragraphs": [...],
                           "paragraph_types": ["text" | "caption" | "list_item", ...]}],
             "full_text": abstract + every paragraph, each once}
        """
        try:
            root = ET.fromstring(xml_text)

            abstract = ""
            abstract_elem = root.find(".//abstract")
            if abstract_elem is not None:
                abstract = self._extract_text(abstract_elem)

            sections = []
            body = root.find(".//body")
            if body is not None:
                self._collect_sections(body, [], sections)

            paragraphs = [p for s in sections for p in s["paragraphs"]]
            return {
                "abstract": abstract,
                "sections": sections,
                "full_text": "\n\n".join([abstract] + paragraphs if abstract else paragraphs),
            }
        except Exception as e:
            print(f"Error parsing XML: {e}")
            return {"abstract": "", "sections": [], "full_text": ""}

    def _collect_sections(self, element, path: List[str], sections: List[Dict]):
        """Add `element`'s own paragraphs as one section, then recurse into its
        <sec> children. Untitled subsections keep their parent's path."""
        own = self._own_paragraphs(element)
        if own:
            sections.append({
                "path": path,
                "heading": " > ".join(path),
                "paragraphs": [text for text, _ in own],
                "paragraph_types": [kind for _, kind in own],  # "text", "caption" or "list_item"
            })

        for child in element:
            if child.tag == "sec":
                title_elem = child.find("title")
                title = "".join(title_elem.itertext()).strip() if title_elem is not None else ""
                self._collect_sections(child, path + [title] if title else path, sections)

    # Elements whose content never belongs in a paragraph's running text
    _NON_PROSE = {"table-wrap", "fig", "disp-formula", "table", "table-wrap-foot"}

    def _own_paragraphs(self, element, kind: str = "text") -> List[tuple]:
        """(text, kind) for each paragraph inside `element`, not counting those
        inside nested <sec> elements (those belong to the subsection).

        - Figures and tables become one "caption" paragraph each (label,
          caption and table footnotes). Table bodies are not included: their
          cells would flatten into strings like "Mean6.62.0".
        - Paragraphs inside lists are marked "list_item".
        - Formulas are dropped."""
        paragraphs = []
        for child in element:
            if child.tag in ("sec", "table", "disp-formula"):
                continue
            if child.tag in ("fig", "table-wrap"):
                caption = self._caption_text(child)
                if caption:
                    paragraphs.append((caption, "caption"))
            elif child.tag == "p":
                text, captions = self._paragraph_text(child)
                if text:
                    paragraphs.append((text, kind))
                # Figures/tables nested inside the paragraph follow it as their own captions
                paragraphs.extend((c, "caption") for c in captions)
            else:
                child_kind = "list_item" if child.tag in ("list", "list-item") else kind
                paragraphs.extend(self._own_paragraphs(child, child_kind))
        return paragraphs

    def _paragraph_text(self, p) -> tuple:
        """A <p>'s own running text, plus the captions of figures/tables nested in it.

        Skipped while collecting text: nested tables, figures and formulas, and
        citation markers (<xref ref-type="bibr">, or a <sup> holding only those).
        The text *after* a skipped element (its XML "tail") is kept."""
        parts, captions = [], []

        def walk(element):
            parts.append(element.text or "")
            for child in element:
                if child.tag in ("fig", "table-wrap"):
                    caption = self._caption_text(child)
                    if caption:
                        captions.append(caption)
                elif child.tag in self._NON_PROSE or self._is_citation(child):
                    pass
                else:
                    walk(child)
                parts.append(child.tail or "")

        walk(p)
        return self._tidy_citation_leftovers("".join(parts)), captions

    @staticmethod
    def _is_citation(element) -> bool:
        """A reference marker: <xref ref-type="bibr">, or a <sup> made only of them
        (superscript citations like "...of IC.<sup>33</sup>" or "<sup>12–14</sup>")."""
        if element.tag == "xref":
            return element.get("ref-type") == "bibr"
        if element.tag == "sup":
            refs = [c for c in element if c.tag == "xref" and c.get("ref-type") == "bibr"]
            if not refs or len(refs) != len(element):
                return False
            leftover = (element.text or "") + "".join(c.tail or "" for c in refs)
            return re.fullmatch(r"[\s,;–\-‒—]*", leftover) is not None
        return False

    @staticmethod
    def _tidy_citation_leftovers(text: str) -> str:
        """Remove the brackets and separators left behind by dropped citations,
        e.g. "[, ]", "( –)", "[]", then normalize spacing."""
        text = re.sub(r"\s*[\[(][\s,;–\-‒—]*[\])]", "", text)
        text = " ".join(text.split())
        return re.sub(r"\s+([.,;:])", r"\1", text)

    def _caption_text(self, element) -> str:
        """One paragraph for a <fig> or <table-wrap>: label, caption and (for
        tables) footnotes, e.g. "Table 1. NRS of pain ... in IC/BPS and OAB"."""
        pieces = []
        label = element.find("label")
        if label is not None:
            pieces.append(" ".join("".join(label.itertext()).split()))
        for part in (element.find("caption"), element.find("table-wrap-foot")):
            if part is None:
                continue
            for p in part.iter():
                if p.tag in ("title", "p"):
                    text, _ = self._paragraph_text(p)
                    if text:
                        pieces.append(text)
        return ". ".join(x.rstrip(".") for x in pieces if x).strip() + ("." if pieces else "")

    def _extract_text(self, element) -> str:
        """Extract all text from an XML element.

        Args:
            element: XML element to extract text from

        Returns:
            Concatenated text content
        """
        text_parts = []

        # Get text from paragraphs (same cleaning as body paragraphs)
        for p in element.findall(".//p"):
            text, _ = self._paragraph_text(p)
            if text:
                text_parts.append(text)

        # If no paragraphs found, get direct text
        if not text_parts:
            text = "".join(element.itertext()).strip()
            if text:
                text_parts.append(text)

        return "\n\n".join(text_parts)

    def parse_article(self, search_result: Dict, full_metadata: Optional[Dict] = None,
                      full_text: Optional[Dict] = None) -> Dict:
        """Parse article data into structured format.

        Args:
            search_result: Result from search API
            full_metadata: Optional full metadata from detailed fetch
            full_text: Optional parsed full text XML (from fetch_full_text_xml)

        Returns:
            Structured article data with full available metadata
        """
        # Use full_metadata if provided, otherwise use search_result
        data = {**search_result, **(full_metadata or {})}

        # Extract authors from authorString if no author list available
        authors = self._parse_authors(data.get("authorString", ""))

        article = {
            "basic_info": {
                "pmcid": data.get("pmcid"),
                "pmid": data.get("pmid"),
                "doi": data.get("doi"),
                "title": data.get("title"),
            },
            "publication": {
                "journal": data.get("journalTitle"),
                "year": int(data.get("pubYear", 0)),
                "volume": data.get("journalVolume"),
                "issue": data.get("journalIssue"),
                "pages": data.get("pageInfo"),
            },
            "authors": authors,
            "abstract": (full_text.get("abstract") if full_text else None) or data.get("abstractText"),
            "keywords": self._parse_keywords(data.get("keywordList", {}).get("keyword", [])),
            "mesh_headings": self._parse_mesh_headings(
                data.get("meshHeadingList", {}).get("meshHeading", [])
            ),
            "full_text": {
                "sections": full_text.get("sections", []) if full_text else [],
                "text": full_text.get("full_text", "") if full_text else "",
            },
            "availability": {
                "in_pmc": data.get("inPMC") == "Y",
                "in_epmc": data.get("inEPMC") == "Y",
                "has_pdf": data.get("hasPDF") == "Y",
                "open_access": data.get("isOpenAccess") == "Y",
                "has_full_text": bool(full_text and full_text.get("full_text")),
            },
            "grant_list": self._parse_grants(data.get("grantList", {}).get("grant", [])),
            "metadata": {
                "ingested_at": datetime.utcnow().isoformat(),
                "source": "EuropePMC",
            }
        }

        return article

    def _parse_authors(self, authors) -> List[str]:
        """Parse author information from authorString."""
        if not authors:
            return []

        if isinstance(authors, str):
            # Split by comma and clean up whitespace
            return [a.strip() for a in authors.split(",") if a.strip()]

        if isinstance(authors, list):
            result = []
            for author in authors:
                if isinstance(author, dict):
                    name = author.get("fullName", "")
                    if name:
                        result.append(name)
                elif isinstance(author, str):
                    result.append(author)
            return result

        return []

    def _parse_keywords(self, keywords) -> List[str]:
        """Parse keyword list."""
        if not keywords:
            return []

        if isinstance(keywords, list):
            return [k.get("keyword") if isinstance(k, dict) else k for k in keywords]
        return []

    def _parse_mesh_headings(self, mesh_headings) -> List[Dict]:
        """Parse MeSH subject headings."""
        parsed = []

        if not mesh_headings:
            return []

        for heading in mesh_headings:
            if isinstance(heading, dict):
                # Qualifiers (subheadings) are nested, e.g. "drug therapy", "etiology"
                qualifiers = heading.get("meshQualifierList", {}).get("meshQualifier", [])
                parsed.append({
                    "descriptor": heading.get("descriptorName"),
                    # Major topic = one of the paper's main subjects (PubMed's "*")
                    "major_topic": heading.get("majorTopic_YN") == "Y"
                                   or any(q.get("majorTopic_YN") == "Y" for q in qualifiers),
                    "qualifiers": [q.get("qualifierName") for q in qualifiers if q.get("qualifierName")],
                })

        return parsed

    def _parse_grants(self, grants) -> List[Dict]:
        """Parse grant information."""
        parsed = []

        if not grants:
            return []

        for grant in grants:
            if isinstance(grant, dict):
                parsed.append({
                    "agency": grant.get("agency"),
                    "country": grant.get("country"),
                    "grant_id": grant.get("grantId"),
                })

        return parsed

    def process_result(self, result: Dict, fetch_full: bool = False,
                       fetch_full_text: bool = True, xml_dir: Optional[Path] = None) -> Dict:
        """Process a single search result into a fully parsed article.

        Fetches additional metadata and, for open-access papers, full text —
        the shared per-article step used by both ingest_papers() and the
        batch runner.

        Args:
            result: One entry from search_papers()/search_page()
            fetch_full: Whether to re-fetch metadata per article. Unnecessary for
                results from search_page(), which already requests resultType=core
            fetch_full_text: Whether to fetch full text XML for open-access papers
            xml_dir: If given, raw XML is saved here as <PMCID>.xml and reused on
                later runs, so a parser change only needs a re-parse, not a download

        Returns:
            Parsed article dict (see parse_article)
        """
        pmid = result.get("pmid")

        full_metadata = None
        if fetch_full and pmid:
            full_metadata = self.fetch_full_metadata(str(pmid))

        full_text = None
        if fetch_full_text:
            data = {**result, **(full_metadata or {})}
            pmcid = data.get("pmcid")
            is_open_access = data.get("isOpenAccess") == "Y"
            if pmcid and is_open_access:
                full_text = self._get_full_text(pmcid, xml_dir)

        return self.parse_article(result, full_metadata, full_text)

    def _get_full_text(self, pmcid: str, xml_dir: Optional[Path]) -> Optional[Dict]:
        """Parsed full text, from a saved XML copy if there is one."""
        if xml_dir is None:
            return self.fetch_full_text_xml(pmcid)

        xml_path = Path(xml_dir) / f"{pmcid}.xml"
        if xml_path.exists():
            xml_text = xml_path.read_text()
        else:
            xml_text = self.download_full_text_xml(pmcid)
            if not xml_text:
                return None
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            xml_path.write_text(xml_text)
        return self._parse_full_text_xml(xml_text)

    def ingest_papers(self, query: str, output_file: Optional[str] = None,
                      fetch_full: bool = False, fetch_full_text: bool = True,
                      max_results: Optional[int] = None) -> List[Dict]:
        """Complete ingestion pipeline: search and parse papers.

        Args:
            query: Search query string
            output_file: Optional JSON file to save results
            fetch_full: Whether to re-fetch metadata for each paper (search results
                are already core records, so this is normally unnecessary)
            fetch_full_text: Whether to fetch full text XML for open-access papers
            max_results: Maximum papers to ingest

        Returns:
            List of parsed articles with available metadata
        """
        print(f"Searching for papers: {query}")
        search_results = self.search_papers(query, max_results=max_results)
        print(f"Found {len(search_results)} papers")

        all_articles = []

        for i, result in enumerate(search_results, 1):
            print(f"Processing {i}/{len(search_results)}: {result.get('pmid')}")
            article = self.process_result(result, fetch_full, fetch_full_text)
            all_articles.append(article)

        # Save to file if requested
        if output_file:
            with open(output_file, "w") as f:
                json.dump(all_articles, f, indent=2)
            print(f"Saved {len(all_articles)} articles to {output_file}")

        return all_articles


if __name__ == "__main__":
    # Initialize pipeline
    pipeline = EuropePMCIngestion()

    # Ingest papers with full metadata
    articles = pipeline.ingest_papers(
        query=IC_QUERY,
        output_file="europepmc_articles.json",
        max_results=10  # Limit for testing
    )

    # Print sample results
    print("\n--- Sample Article ---")
    if articles:
        print(json.dumps(articles[0], indent=2))
