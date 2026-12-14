import os

from research.providers.common import (
    clean_text,
    request_json,
    empty_publication,
    normalise_doi,
    doi_url,
    safe_int,
)


BASE_URL = "https://api.crossref.org/works"


def normalise_work(work: dict) -> dict:

    publication = empty_publication("Crossref")

    titles = work.get("title") or []

    title = titles[0] if titles else ""

    authors = []

    for author in work.get("author", []):

        name = clean_text(
            f"{author.get('given', '')} "
            f"{author.get('family', '')}"
        )

        if name:
            authors.append(name)

    container_titles = work.get("container-title") or []

    journal = (
        container_titles[0]
        if container_titles
        else ""
    )

    date_parts = (
        work.get("published", {}).get("date-parts", [[]])
    )

    year = None
    publication_date = ""

    if date_parts and date_parts[0]:

        year = safe_int(date_parts[0][0])

        publication_date = "-".join(
            str(part) for part in date_parts[0]
        )

    doi = normalise_doi(
        work.get("DOI")
    )

    abstract = clean_text(
        work.get("abstract")
    )

    # Crossref abstracts may contain HTML tags.
    import re

    abstract = re.sub(
        r"<[^>]+>",
        " ",
        abstract
    )

    abstract = clean_text(abstract)

    publication.update({

        "source_id": doi,

        "title": clean_text(title),

        "authors": authors,

        "publication_year": year,

        "publication_date": publication_date,

        "journal": clean_text(journal),

        "abstract": abstract,

        "doi": doi,

        "url": (
            doi_url(doi)
            or clean_text(work.get("URL"))
        ),

        "type": clean_text(
            work.get("type")
        ),

    })

    return publication


def search_crossref(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    params = {

        "query": query,

        "rows": min(max(limit, 1), 100),

        "select": (
            "DOI,title,author,published,"
            "container-title,abstract,type,URL"
        ),

    }

    email = os.getenv("NCBI_EMAIL")

    if email:
        params["mailto"] = email

    data = request_json(
        BASE_URL,
        params=params,
    )

    items = (
        data.get("message", {})
        .get("items", [])
    )

    return [

        normalise_work(work)

        for work in items

        if work.get("title")

    ]