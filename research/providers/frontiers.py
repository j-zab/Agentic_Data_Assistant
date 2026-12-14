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


DEFAULT_BASE_URL = (
    "https://search-api.frontiersin.org"
)


def normalise_article(article: dict) -> dict:

    publication = empty_publication("Frontiers")

    authors = []

    raw_authors = (
        article.get("authors")
        or article.get("author")
        or []
    )

    if isinstance(raw_authors, list):

        for author in raw_authors:

            if isinstance(author, dict):

                name = (
                    author.get("name")
                    or author.get("full_name")
                    or author.get("display_name")
                )

                if name:
                    authors.append(clean_text(name))

            elif author:

                authors.append(clean_text(author))

    doi = normalise_doi(
        article.get("doi")
        or article.get("DOI")
    )

    article_id = clean_text(
        article.get("id")
        or article.get("article_id")
    )

    url = (
        clean_text(
            article.get("url")
            or article.get("article_url")
        )
        or (
            f"https://www.frontiersin.org/articles/{doi}"
            if doi
            else doi_url(doi)
        )
    )

    publication.update({

        "source_id": article_id or doi,

        "title": clean_text(
            article.get("title")
        ),

        "authors": authors,

        "publication_year": safe_int(
            article.get("publication_year")
            or article.get("year")
        ),

        "publication_date": clean_text(
            article.get("publication_date")
            or article.get("date")
        ),

        "journal": clean_text(
            article.get("journal")
            or article.get("journal_name")
        ),

        "abstract": clean_text(
            article.get("abstract")
            or article.get("description")
        ),

        "doi": doi,

        "url": url,

        "open_access": True,

        "type": clean_text(
            article.get("type")
        ),

    })

    return publication


def search_frontiers(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    endpoint = os.getenv(
        "FRONTIERS_SEARCH_ENDPOINT"
    )

    query_parameter = os.getenv(
        "FRONTIERS_QUERY_PARAMETER"
    )

    if not endpoint or not query_parameter:

        raise ProviderNotConfiguredError(
            "Frontiers is not configured. Verify the "
            "Search API operation in "
            "https://search-api.frontiersin.org/api/V1/swagger "
            "and configure FRONTIERS_SEARCH_ENDPOINT and "
            "FRONTIERS_QUERY_PARAMETER."
        )

    base_url = os.getenv(
        "FRONTIERS_BASE_URL",
        DEFAULT_BASE_URL,
    )

    if not endpoint.startswith(("http://", "https://")):

        endpoint = (
            base_url.rstrip("/")
            + "/"
            + endpoint.lstrip("/")
        )

    params = {
        query_parameter: query,
    }

    data = request_json(
        endpoint,
        params=params,
    )

    # The response shape depends on the selected
    # Search API operation. Support common envelopes.

    if isinstance(data, list):

        items = data

    else:

        items = (
            data.get("results")
            or data.get("items")
            or data.get("articles")
            or data.get("data")
            or []
        )

    if isinstance(items, dict):

        items = (
            items.get("items")
            or items.get("results")
            or []
        )

    if not isinstance(items, list):

        return []

    return [

        normalise_article(article)

        for article in items[:limit]

        if isinstance(article, dict)

    ]