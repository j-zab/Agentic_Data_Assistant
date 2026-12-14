import os

from research.providers.common import (
    clean_text,
    request_json,
    empty_publication,
    normalise_doi,
    doi_url,
    safe_int,
)


BASE_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index):

    if not isinstance(inverted_index, dict):
        return ""

    positioned_words = []

    for word, positions in inverted_index.items():

        if not isinstance(positions, list):
            continue

        for position in positions:

            if isinstance(position, int):

                positioned_words.append(
                    (position, word)
                )

    positioned_words.sort(
        key=lambda item: item[0]
    )

    return " ".join(
        word for _, word in positioned_words
    )


def normalise_work(work: dict) -> dict:

    publication = empty_publication("OpenAlex")

    authors = []

    for authorship in work.get("authorships", []):

        author = (
            authorship
            .get("author", {})
            .get("display_name")
        )

        if author:
            authors.append(clean_text(author))

    primary_location = (
        work.get("primary_location") or {}
    )

    source = primary_location.get("source") or {}

    doi = normalise_doi(work.get("doi"))

    publication.update({

        "source_id": clean_text(work.get("id")),

        "title": clean_text(work.get("title")),

        "authors": authors,

        "publication_year": safe_int(
            work.get("publication_year")
        ),

        "publication_date": clean_text(
            work.get("publication_date")
        ),

        "journal": clean_text(
            source.get("display_name")
        ),

        "abstract": reconstruct_abstract(
            work.get("abstract_inverted_index")
        ),

        "doi": doi,

        "url": (
            doi_url(doi)
            or clean_text(work.get("id"))
        ),

        "open_access": (
            work.get("open_access", {}).get("is_oa")
        ),

        "cited_by_count": safe_int(
            work.get("cited_by_count")
        ),

        "type": clean_text(work.get("type")),

    })

    return publication


def search_openalex(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    params = {

        "search": query,

        "per_page": min(max(limit, 1), 100),

        "select": (
            "id,doi,title,publication_year,"
            "publication_date,authorships,"
            "primary_location,abstract_inverted_index,"
            "open_access,cited_by_count,type"
        ),

    }

    api_key = os.getenv("OPENALEX_API_KEY")

    if api_key:
        params["api_key"] = api_key

    data = request_json(
        BASE_URL,
        params=params,
    )

    return [

        normalise_work(work)

        for work in data.get("results", [])

        if work.get("title")

    ]