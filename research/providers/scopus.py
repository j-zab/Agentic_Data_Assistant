import os

from research.providers.common import (
    clean_text,
    request_json,
    empty_publication,
    normalise_doi,
    doi_url,
    safe_int,
    ProviderNotConfiguredError,
)


BASE_URL = (
    "https://api.elsevier.com/content/search/scopus"
)


def get_headers():

    api_key = os.getenv("ELSEVIER_API_KEY")

    if not api_key:

        raise ProviderNotConfiguredError(
            "Scopus requires ELSEVIER_API_KEY."
        )

    headers = {
        "X-ELS-APIKey": api_key,
        "Accept": "application/json",
    }

    institutional_token = os.getenv(
        "ELSEVIER_INSTTOKEN"
    )

    if institutional_token:

        headers["X-ELS-Insttoken"] = institutional_token

    return headers


def normalise_entry(entry: dict) -> dict:

    publication = empty_publication("Scopus")

    authors = []

    raw_authors = (
        entry.get("author")
        or []
    )

    if isinstance(raw_authors, dict):
        raw_authors = [raw_authors]

    for author in raw_authors:

        name = clean_text(
            author.get("authname")
            or author.get("ce:indexed-name")
        )

        if name:
            authors.append(name)

    doi = normalise_doi(
        entry.get("prism:doi")
    )

    publication.update({

        "source_id": clean_text(
            entry.get("dc:identifier")
        ),

        "title": clean_text(
            entry.get("dc:title")
        ),

        "authors": authors,

        "publication_year": safe_int(
            entry.get("prism:coverDate", "")[:4]
        ),

        "publication_date": clean_text(
            entry.get("prism:coverDate")
        ),

        "journal": clean_text(
            entry.get("prism:publicationName")
        ),

        "abstract": clean_text(
            entry.get("dc:description")
        ),

        "doi": doi,

        "url": (
            doi_url(doi)
            or clean_text(
                entry.get("prism:url")
            )
        ),

        "cited_by_count": safe_int(
            entry.get("citedby-count")
        ),

        "type": clean_text(
            entry.get("subtypeDescription")
        ),

    })

    return publication


def search_scopus(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    headers = get_headers()

    params = {

        "query": f"TITLE-ABS-KEY({query})",

        "count": min(max(limit, 1), 100),

        "start": 0,

        "view": "STANDARD",

    }

    data = request_json(
        BASE_URL,
        params=params,
        headers=headers,
    )

    entries = (
        data.get("search-results", {})
        .get("entry", [])
    )

    return [

        normalise_entry(entry)

        for entry in entries

        if entry.get("dc:title")

    ]