"""
Example usage of the Europe PMC ingestion pipeline.
"""

from europepmc import EuropePMCIngestion
import json

# Example 1: Search and ingest papers with metadata + full text
print("Example 1: Search and ingest papers with metadata + full text")
print("-" * 50)

pipeline = EuropePMCIngestion(delay=0.5)

articles = pipeline.ingest_papers(
    query="interstitial cystitis signaling pathways",
    output_file="bladder_pain_articles.json",
    fetch_full=True,
    fetch_full_text=True,  # Fetches full text XML for open-access papers
    max_results=10
)

print(f"Ingested {len(articles)} articles\n")

# Show sample metadata
if articles:
    article = articles[0]
    print("Sample article metadata:")
    print(f"  Title: {article['basic_info']['title'][:60]}...")
    print(f"  Authors: {', '.join(article['authors'][:3])}")
    print(f"  Journal: {article['publication']['journal']} ({article['publication']['year']})")
    print(f"  DOI: {article['basic_info']['doi']}")
    print(f"  Open Access: {article['availability']['open_access']}")
    print(f"  Has Full Text: {article['availability']['has_full_text']}")
    print()

# Show full text sections for any open-access article found
full_text_article = next((a for a in articles if a["availability"]["has_full_text"]), None)
if full_text_article:
    print(f"Full text found for: {full_text_article['basic_info']['title'][:60]}...")
    print(f"  Sections: {list(full_text_article['full_text']['sections'].keys())[:5]}...")
    print(f"  Total text length: {len(full_text_article['full_text']['text'])} characters")
else:
    print("No open-access full text found in this batch.")
print()


# Example 2: Search without full metadata or full text (fastest)
print("Example 2: Quick search - metadata and text skipped")
print("-" * 50)

pipeline = EuropePMCIngestion(delay=0.2)

articles = pipeline.ingest_papers(
    query="cancer immunotherapy",
    output_file="cancer_articles.json",
    fetch_full=False,       # Skip extra metadata lookup
    fetch_full_text=False,  # Skip full text fetching
    max_results=50
)

print(f"Ingested {len(articles)} articles\n")


# Example 3: Custom processing - only fetch full text for recent papers
print("Example 3: Custom processing")
print("-" * 50)

pipeline = EuropePMCIngestion()

search_results = pipeline.search_papers(
    query="COVID-19 vaccine",
    page_size=50,
    max_results=20
)

processed_articles = []
for result in search_results:
    pmid = result.get("pmid")

    full_metadata = None
    full_text = None

    # Only fetch extra data for recent, open-access papers
    if int(result.get("pubYear", 0)) >= 2022:
        full_metadata = pipeline.fetch_full_metadata(str(pmid))
        data = {**result, **(full_metadata or {})}
        if data.get("pmcid") and data.get("isOpenAccess") == "Y":
            full_text = pipeline.fetch_full_text_xml(data["pmcid"])

    article = pipeline.parse_article(result, full_metadata, full_text)
    processed_articles.append(article)

with open("covid_vaccine_recent.json", "w") as f:
    json.dump(processed_articles, f, indent=2)

print(f"Processed {len(processed_articles)} articles\n")


# Example 4: Extract specific fields
print("Example 4: Extract specific information")
print("-" * 50)

pipeline = EuropePMCIngestion()

articles = pipeline.ingest_papers(
    query="machine learning diagnosis",
    fetch_full=True,
    fetch_full_text=False,
    max_results=5
)

for article in articles:
    title = article["basic_info"]["title"]
    authors = article["authors"]
    year = article["publication"]["year"]

    print(f"{year}: {title}")
    print(f"   Authors: {', '.join(authors[:3])}")
    print()
