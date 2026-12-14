from research.providers.common import (
    clean_text,
    request_json,
    empty_publication,
    normalise_doi,
    doi_url,
    safe_int,
)


BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def normalise_article(article: dict) -> dict:

    publication = empty_publication("Europe PMC")

    author_string = clean_text(
        article.get("authorString")
    )

    authors = [
        clean_text(author)
        for author in author_string.split(",")
        if clean_text(author)
    ]

    doi = normalise_doi(
        article.get("doi")
    )

    pmid = clean_text(
        article.get("pmid")
    )

    pmcid = clean_text(
        article.get("pmcid")
    )

    if pmid:

        url = (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        )

    elif pmcid:

        url = (
            f"https://europepmc.org/articles/{pmcid}"
        )

    else:

        url = doi_url(doi)

    publication.update({

        "source_id": (
            pmid or pmcid or clean_text(article.get("id"))
        ),

        "title": clean_text(
            article.get("title")
        ),

        "authors": authors,

        "publication_year": safe_int(
            article.get("firstPublicationDate", "")[:4]
        ),

        "publication_date": clean_text(
            article.get("firstPublicationDate")
        ),

        "journal": clean_text(
            article.get("journalTitle")
        ),

        "abstract": clean_text(
            article.get("abstractText")
        ),

        "doi": doi,

        "url": url,

        "open_access": (
            True if pmcid else None
        ),

        "type": clean_text(
            article.get("pubType")
        ),

    })

    return publication


def search_europe_pmc(
    query: str,
    limit: int = 10,
) -> list[dict]:

    query = clean_text(query)

    if not query:
        return []

    params = {

        "query": query,

        "format": "json",

        "pageSize": min(max(limit, 1), 100),

        "resultType": "core",

    }

    data = request_json(
        f"{BASE_URL}/search",
        params=params,
    )

    return [

        normalise_article(article)

        for article in data.get("resultList", {}).get("result", [])

        if article.get("title")

    ]