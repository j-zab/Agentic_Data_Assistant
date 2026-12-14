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
    "https://api.elsevier.com/content/search/sciencedirect"
)


def get_headers():

    api_key = os.getenv("ELSEVIER_API_KEY")

    if not api_key:

        raise ProviderNotConfiguredError(
            "ScienceDirect requires ELSEVIER_API_KEY."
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


def normalise_article(article: dict) -> dict:

    publication = empty_publication("ScienceDirect")

    authors = []

    raw_authors = (
        article.get("authors", {})
        .get("author", [])
    )

    if isinstance(raw_authors, dict):
        raw_authors = [raw_authors]

    for author in raw_authors:

        name = clean_text(
            author.get("$")
            or author.get("ce:indexed-name")
            or author.get("indexed-name")
        )

        if name:
            authors.append(name)

    doi = normalise_doi(
        article.get("prism:doi")
        or article.get("doi")
    )

    publication.update({

        "source_id": clean_text(
            article.get("pii")
        ),

        "title": clean_text(
            article.get("dc:title")
            or article.get("title")
        ),

        "authors": authors,

        "publication_year": safe_int(
            article.get("prism:coverDate", "")[:4]
        ),

        "publication_date": clean_text(
            article.get("prism:coverDate")
        ),

        "journal": clean_text(
            article.get("prism:publicationName")
        ),

        "abstract": clean_text(
            article.get("dc:description")
            or article.get("description")
        ),

        "doi": doi,

        "url": (
            doi_url(doi)
            or clean_text(
                article.get("link", [{}])[0].get("@href")
                if isinstance(article.get("link"), list)
                and article.get("link")
                else ""
            )
        ),

        "type": clean_text(
            article.get("prism:aggregationType")
        ),

    })

    return publication


def search_sciencedirect(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    headers = get_headers()

    params = {

        "query": query,

        "count": min(max(limit, 1), 100),

        "start": 0,

    }

    data = request_json(
        BASE_URL,
        params=params,
        headers=headers,
    )

    search_results = (
        data.get("search-results", {})
        .get("entry", [])
    )

    return [

        normalise_article(article)

        for article in search_results

        if article.get("dc:title")

    ]