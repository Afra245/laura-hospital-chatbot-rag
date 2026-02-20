"""
PubMed data ingestion module for RAG pipeline.

Uses Biopython Entrez API to search PubMed for medical research papers
related to symptoms and fetch abstracts as document chunks.
"""

from __future__ import annotations

import time
from typing import List, Optional, Set

from Bio import Entrez
from tqdm import tqdm

# NCBI requires an email for Entrez API usage
Entrez.email = "your-email@example.com"
Entrez.api_key = None  # Set for higher rate limit (10 vs 3 req/sec)

# Default search terms: symptoms and conditions
DEFAULT_SEARCH_TERMS = [
    "fever",
    "infection",
    "chest pain",
    "autoimmune",
    "neurological disorders",
]

# API limits
BATCH_SIZE = 100  # PMIDs per efetch request
REQUESTS_PER_SECOND = 3  # NCBI limit without API key


def _esearch_pmids(
    term: str,
    max_results: int = 500,
) -> List[str]:
    """Search PubMed and return PMIDs. Handles API failures."""
    try:
        handle = Entrez.esearch(
            db="pubmed",
            term=term,
            retmax=max_results,
            retmode="xml",
            sort="relevance",
        )
        record = Entrez.read(handle)
        handle.close()
        return record.get("IdList", [])
    except Exception as e:
        tqdm.write(f"esearch failed for '{term}': {e}")
        return []


def _efetch_abstracts(pmids: List[str]) -> List[str]:
    """Fetch abstracts for given PMIDs. Handles API failures."""
    if not pmids:
        return []

    try:
        handle = Entrez.efetch(
            db="pubmed",
            id=pmids,
            rettype="xml",
            retmode="xml",
        )
        records = Entrez.read(handle)
        handle.close()
    except Exception as e:
        tqdm.write(f"efetch failed for {len(pmids)} PMIDs: {e}")
        return []

    documents = []
    articles = records.get("PubmedArticle", [])
    if not articles and "PubmedBookArticle" in records:
        articles = records["PubmedBookArticle"]

    for article in articles:
        try:
            if "PubmedArticle" in records:
                medline = article["MedlineCitation"]["Article"]
            else:
                medline = article["BookDocument"]

            title = medline.get("ArticleTitle", "")
            if isinstance(title, list):
                title = " ".join(str(t) for t in title)

            abstract_parts = []
            abstract_node = medline.get("Abstract") or {}
            abstract_text = abstract_node.get("AbstractText", [])
            if not isinstance(abstract_text, list):
                abstract_text = [abstract_text] if abstract_text else []
            for part in abstract_text:
                abstract_parts.append(str(part))

            abstract = " ".join(abstract_parts).strip()
            if not abstract:
                abstract = title or "(No abstract available)"

            doc = f"{title}\n\n{abstract}".strip() if title else abstract
            if doc:
                documents.append(doc)
        except (KeyError, TypeError) as e:
            tqdm.write(f"Skipping malformed article: {e}")
            continue

    return documents


def fetch_pubmed_documents(
    search_terms: Optional[List[str]] = None,
    max_results_per_term: int = 500,
    batch_size: int = BATCH_SIZE,
    delay: float = 1.0 / REQUESTS_PER_SECOND,
    email: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    """
    Search PubMed for medical papers and return abstracts as documents.

    Args:
        search_terms: Medical/symptom terms to search. Defaults to fever,
            infection, chest pain, autoimmune, neurological disorders.
        max_results_per_term: Max PMIDs to retrieve per search term.
        batch_size: PMIDs per efetch request.
        delay: Seconds between API requests (for rate limiting).
        email: Override Entrez email.
        api_key: NCBI API key for higher rate limit.

    Returns:
        List of document strings (title + abstract) for RAG ingestion.
    """
    if email:
        Entrez.email = email
    if api_key:
        Entrez.api_key = api_key

    terms = search_terms or DEFAULT_SEARCH_TERMS
    all_pmids: Set[str] = set()

    for term in tqdm(terms, desc="Searching PubMed"):
        pmids = _esearch_pmids(term, max_results=max_results_per_term)
        all_pmids.update(pmids)
        time.sleep(delay)

    pmids_list = list(all_pmids)

    documents = []
    for i in tqdm(
        range(0, len(pmids_list), batch_size),
        desc="Fetching abstracts",
        unit="batch",
    ):
        batch = pmids_list[i : i + batch_size]
        docs = _efetch_abstracts(batch)
        documents.extend(docs)
        time.sleep(delay)

    return documents


if __name__ == "__main__":
    docs = fetch_pubmed_documents(
        max_results_per_term=10,  # Small for testing
        email="your-email@example.com",
    )
    print(f"Fetched {len(docs)} documents")
    if docs:
        print("\n--- Sample document ---")
        print(docs[0][:500] + "..." if len(docs[0]) > 500 else docs[0])
