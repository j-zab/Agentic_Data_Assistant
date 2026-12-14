
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

from research.providers.common import (
    AcademicProviderError,
    clean_text,
    request_json,
    request_xml,
    empty_publication,
    normalise_doi,
    doi_url,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

logger = logging.getLogger(__name__)

PUBMED_BATCH_SIZE = 20
PUBMED_MAX_RESULTS = 100

# Keep below NCBI's published request-rate limits.
REQUEST_INTERVAL_NO_KEY = 0.36
REQUEST_INTERVAL_WITH_KEY = 0.11

_request_lock = threading.Lock()
_last_request_time = 0.0


# ============================================================
# COMMON NCBI PARAMETERS
# ============================================================

def get_common_params() -> dict:
    """
    Return common NCBI E-utilities parameters.

    NCBI_EMAIL and NCBI_API_KEY are optional environment
    variables. Configure NCBI_EMAIL for deployed use.
    """

    params = {
        "tool": "SymbioVector",
    }

    email = clean_text(os.getenv("NCBI_EMAIL", ""))
    api_key = clean_text(os.getenv("NCBI_API_KEY", ""))

    if email:
        params["email"] = email

    if api_key:
        params["api_key"] = api_key

    return params


# ============================================================
# REQUEST PACING
# ============================================================

def _paced_request(
    request_function,
    url: str,
    params: dict,
):
    """
    Pace PubMed requests made by this process.

    This does not coordinate request rates across multiple
    server processes or machines.
    """

    global _last_request_time

    interval = (
        REQUEST_INTERVAL_WITH_KEY
        if params.get("api_key")
        else REQUEST_INTERVAL_NO_KEY
    )

    with _request_lock:

        now = time.monotonic()

        remaining = (
            _last_request_time + interval - now
        )

        if remaining > 0:
            time.sleep(remaining)

        _last_request_time = time.monotonic()

        return request_function(
            url,
            params=params,
        )


# ============================================================
# EXTRACT PUBLICATION YEAR
# ============================================================

def extract_year(article_data):
    """
    Extract publication year from PubMed XML.

    Use journal publication year first, then MedlineDate,
    then electronic publication dates where available.
    """

    if article_data is None:
        return None

    date_paths = (
        "Journal/JournalIssue/PubDate/Year",
        "ArticleDate/Year",
    )

    for path in date_paths:

        year = clean_text(
            article_data.findtext(path, "")
        )

        if re.fullmatch(r"(?:19|20)\d{2}", year):
            return year

    medline_date = clean_text(
        article_data.findtext(
            "Journal/JournalIssue/PubDate/MedlineDate",
            "",
        )
    )

    match = re.search(
        r"\b(?:19|20)\d{2}\b",
        medline_date,
    )

    if match:
        return match.group(0)

    return None


# ============================================================
# NORMALISE PUBMED ARTICLE
# ============================================================

def normalise_article(article) -> dict:
    """
    Convert a PubMed XML article into the standard
    SymbioVector publication structure.
    """

    publication = empty_publication("PubMed")

    citation = article.find("MedlineCitation")

    article_data = article.find(
        "MedlineCitation/Article"
    )

    if article_data is None:
        return publication

    # --------------------------------------------------------
    # PMID
    # --------------------------------------------------------

    pmid = ""

    if citation is not None:

        pmid = clean_text(
            citation.findtext("PMID", "")
        )

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    title = ""

    title_element = article_data.find(
        "ArticleTitle"
    )

    if title_element is not None:

        title = clean_text(
            "".join(title_element.itertext())
        )

    # --------------------------------------------------------
    # AUTHORS
    # --------------------------------------------------------

    authors = []

    for author in article_data.findall(
        "AuthorList/Author"
    ):

        collective = clean_text(
            author.findtext("CollectiveName", "")
        )

        fore_name = clean_text(
            author.findtext("ForeName", "")
        )

        last_name = clean_text(
            author.findtext("LastName", "")
        )

        initials = clean_text(
            author.findtext("Initials", "")
        )

        if collective:

            author_name = collective

        else:

            given_name = fore_name or initials

            author_name = clean_text(
                f"{given_name} {last_name}"
            )

        if author_name:
            authors.append(author_name)

    # --------------------------------------------------------
    # ABSTRACT
    # --------------------------------------------------------

    abstract_parts = []

    for element in article_data.findall(
        "Abstract/AbstractText"
    ):

        label = clean_text(
            element.attrib.get("Label", "")
        )

        abstract_text = clean_text(
            "".join(element.itertext())
        )

        if not abstract_text:
            continue

        if label:

            abstract_parts.append(
                f"{label}: {abstract_text}"
            )

        else:

            abstract_parts.append(
                abstract_text
            )

    abstract = " ".join(abstract_parts)

    # --------------------------------------------------------
    # JOURNAL
    # --------------------------------------------------------

    journal = clean_text(
        article_data.findtext(
            "Journal/Title",
            "",
        )
    )

    if not journal:

        journal = clean_text(
            article_data.findtext(
                "Journal/ISOAbbreviation",
                "",
            )
        )

    # --------------------------------------------------------
    # DOI
    # --------------------------------------------------------

    doi = ""

    for identifier in article.findall(
        "PubmedData/ArticleIdList/ArticleId"
    ):

        if (
            identifier.attrib.get(
                "IdType", ""
            ).lower() == "doi"
        ):

            doi = normalise_doi(
                identifier.text
            )

            if doi:
                break

    # Alternative DOI location in PubMed XML.
    if not doi:

        for identifier in article_data.findall(
            ".//ELocationID"
        ):

            if (
                identifier.attrib.get(
                    "EIdType", ""
                ).lower() == "doi"
            ):

                doi = normalise_doi(
                    identifier.text
                )

                if doi:
                    break

    # --------------------------------------------------------
    # PUBLICATION URL
    # --------------------------------------------------------

    if pmid:

        url = (
            "https://pubmed.ncbi.nlm.nih.gov/"
            f"{pmid}/"
        )

    elif doi:

        url = doi_url(doi)

    else:

        url = ""

    # --------------------------------------------------------
    # PUBLICATION TYPE
    # --------------------------------------------------------

    publication_type = "journal article"

    publication_types = [
        clean_text(element.text).lower()
        for element in article_data.findall(
            "PublicationTypeList/PublicationType"
        )
        if element.text
    ]

    if "review" in publication_types:
        publication_type = "review"

    elif "systematic review" in publication_types:
        publication_type = "systematic review"

    elif "meta-analysis" in publication_types:
        publication_type = "meta-analysis"

    # --------------------------------------------------------
    # STANDARD OUTPUT
    # --------------------------------------------------------

    publication.update({
        "source_id": pmid,
        "title": title,
        "authors": authors,
        "publication_year": extract_year(
            article_data
        ),
        "journal": journal,
        "abstract": abstract,
        "doi": doi,
        "url": url,
        "type": publication_type,
    })

    return publication


# ============================================================
# VALIDATE PUBMED IDS
# ============================================================

def _validate_pubmed_ids(ids) -> list[str]:
    """
    Keep unique, valid, numeric PubMed identifiers.

    Reject malformed values before constructing efetch
    requests.
    """

    if not isinstance(ids, list):
        raise AcademicProviderError(
            "PubMed ESearch returned an invalid PMID list."
        )

    valid_ids = []
    seen = set()

    for identifier in ids:

        pmid = clean_text(
            str(identifier)
        )

        if not re.fullmatch(r"\d+", pmid):

            logger.warning(
                "Ignoring malformed PubMed ID: %s",
                pmid[:50],
            )

            continue

        if pmid not in seen:

            seen.add(pmid)
            valid_ids.append(pmid)

    return valid_ids


# ============================================================
# DETECT HTTP 400
# ============================================================

def _is_bad_request(exc: Exception) -> bool:
    """
    Detect a rejected HTTP 400 request.

    Prefer status_code where supplied by common.py.
    Retain a narrow message fallback for wrappers that
    do not attach HTTP status metadata.
    """

    status_code = getattr(
        exc,
        "status_code",
        None,
    )

    if status_code is not None:

        try:
            return int(status_code) == 400
        except (TypeError, ValueError):
            return False

    message = str(exc)

    return bool(
        re.search(
            r"\bHTTP\s+400\b",
            message,
            flags=re.IGNORECASE,
        )
    )


# ============================================================
# FETCH ONE PUBMED BATCH
# ============================================================

def _fetch_pubmed_batch(
    ids: list[str],
):
    """
    Retrieve PubMed records for a validated PMID batch.
    """

    if not ids:
        return []

    fetch_params = {
        **get_common_params(),
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
        "rettype": "abstract",
    }

    logger.info(
        "PubMed EFetch: requesting %d records",
        len(ids),
    )

    try:

        root = _paced_request(
            request_xml,
            f"{BASE_URL}/efetch.fcgi",
            fetch_params,
        )

    except AcademicProviderError as exc:

        logger.warning(
            "PubMed EFetch failed for %d IDs: %s",
            len(ids),
            exc,
        )

        raise

    if root is None:

        raise AcademicProviderError(
            "PubMed EFetch returned an empty XML response."
        )

    if root.tag == "PubmedArticle":

        return [root]

    articles = root.findall(
        ".//PubmedArticle"
    )

    if not articles:

        logger.warning(
            "PubMed EFetch returned no article records "
            "for %d requested IDs. XML root: %s",
            len(ids),
            root.tag,
        )

    return articles


# ============================================================
# FETCH WITH HTTP 400 RECOVERY
# ============================================================

def _fetch_with_recovery(
    ids: list[str],
):
    """
    Retrieve PubMed articles in batches.

    If a batch receives HTTP 400, retry its identifiers
    individually to identify rejected records.

    Non-400 failures propagate to the search orchestrator.
    """

    all_articles = []

    first_bad_request = None
    successful_fetches = 0

    for start in range(
        0,
        len(ids),
        PUBMED_BATCH_SIZE,
    ):

        batch = ids[
            start:start + PUBMED_BATCH_SIZE
        ]

        try:

            articles = _fetch_pubmed_batch(
                batch
            )

            successful_fetches += 1

            all_articles.extend(
                articles
            )

        except AcademicProviderError as exc:

            if not _is_bad_request(exc):
                raise

            if first_bad_request is None:
                first_bad_request = exc

            logger.warning(
                "PubMed batch rejected with HTTP 400. "
                "Retrying %d PMIDs individually.",
                len(batch),
            )

            for pmid in batch:

                try:

                    articles = _fetch_pubmed_batch(
                        [pmid]
                    )

                    successful_fetches += 1

                    all_articles.extend(
                        articles
                    )

                except AcademicProviderError as single_exc:

                    if not _is_bad_request(single_exc):
                        raise

                    logger.warning(
                        "Skipping PMID %s after HTTP 400: %s",
                        pmid,
                        single_exc,
                    )

    # Do not silently report an entirely failed fetch
    # as a valid empty search result.
    if (
        successful_fetches == 0
        and first_bad_request is not None
    ):

        raise first_bad_request

    return all_articles


# ============================================================
# SEARCH PUBMED
# ============================================================

def search_pubmed(
    query: str,
    limit: int = 10,
) -> list[dict]:
    """
    Search PubMed and retrieve publication metadata.

    Compatible with SymbioVector academic_search.py.

    Processing:
    1. Validate the search query.
    2. Run PubMed ESearch.
    3. Validate returned PMIDs.
    4. Retrieve records in small batches.
    5. Recover from rejected HTTP 400 batches.
    6. Normalise publication metadata.
    7. Return a standard list of publication dictionaries.
    """

    query = clean_text(query)

    if not query:
        return []

    if not isinstance(limit, int) or limit < 1:
        raise ValueError(
            "PubMed limit must be a positive integer."
        )

    limit = min(
        limit,
        PUBMED_MAX_RESULTS,
    )

    logger.info(
        "PubMed search started. Query: %s | Limit: %d",
        query[:300],
        limit,
    )

    # --------------------------------------------------------
    # STEP 1: ESEARCH
    # --------------------------------------------------------

    search_params = {
        **get_common_params(),
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retmax": limit,
        "sort": "relevance",
    }

    search_data = _paced_request(
        request_json,
        f"{BASE_URL}/esearch.fcgi",
        search_params,
    )

    if not isinstance(search_data, dict):

        raise AcademicProviderError(
            "PubMed ESearch returned invalid JSON."
        )

    esearch_result = search_data.get(
        "esearchresult"
    )

    if not isinstance(esearch_result, dict):

        raise AcademicProviderError(
            "PubMed ESearch returned an invalid result."
        )

    if esearch_result.get("ERROR"):

        raise AcademicProviderError(
            f"PubMed ESearch error: "
            f"{esearch_result['ERROR']}"
        )

    # --------------------------------------------------------
    # STEP 2: VALIDATE IDS
    # --------------------------------------------------------

    ids = _validate_pubmed_ids(
        esearch_result.get(
            "idlist",
            [],
        )
    )

    if not ids:

        logger.info(
            "PubMed returned no valid results."
        )

        return []

    logger.info(
        "PubMed ESearch returned %d valid PMIDs.",
        len(ids),
    )

    # --------------------------------------------------------
    # STEP 3: FETCH XML RECORDS
    # --------------------------------------------------------

    articles = _fetch_with_recovery(
        ids
    )

    # --------------------------------------------------------
    # STEP 4: NORMALISE
    # --------------------------------------------------------

    publications = []
    seen_pmids = set()

    for article in articles:

        publication = normalise_article(
            article
        )

        pmid = publication.get(
            "source_id"
        )

        title = publication.get(
            "title"
        )

        if not pmid or not title:
            continue

        if pmid in seen_pmids:
            continue

        seen_pmids.add(
            pmid
        )

        publications.append(
            publication
        )

    logger.info(
        "PubMed search completed. "
        "Publications retrieved: %d",
        len(publications),
    )

    return publications[:limit]
