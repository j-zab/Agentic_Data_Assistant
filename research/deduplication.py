
"""
Cross-provider publication deduplication
for the SymbioVector academic research system.
"""

import re
from difflib import SequenceMatcher
from typing import Any


DEFAULT_FUZZY_THRESHOLD = 0.94


def _text(value: Any) -> str:
    """Convert values into normalized text."""

    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)

    return re.sub(r"\s+", " ", str(value)).strip()


def _normalise_doi(value: Any) -> str:
    """Normalize DOI identifiers."""

    doi = _text(value).lower()

    doi = re.sub(
        r"^https?://(?:dx\.)?doi\.org/",
        "",
        doi
    )

    doi = re.sub(r"^doi:\s*", "", doi)

    return doi.strip().rstrip(" .;,)").lower()


def _normalise_title(value: Any) -> str:
    """Normalize publication titles for comparison."""

    title = _text(value).lower()

    title = re.sub(r"&amp;", "and", title)

    title = re.sub(
        r"[^\w\s]",
        " ",
        title
    )

    return re.sub(r"\s+", " ", title).strip()


def _publication_year(record: dict) -> str:
    """Extract a usable publication year."""

    value = record.get("publication_year")

    if value is None or value == "":
        value = record.get("publication_date")

    if value is None:
        return ""

    match = re.search(r"\b(?:19|20)\d{2}\b", str(value))

    return match.group(0) if match else ""


def _has_value(value: Any) -> bool:
    return value is not None and value != "" and value != []


def _provider(record: dict) -> str:
    return _text(
        record.get("source_database")
    )


def _source_id(record: dict) -> str:
    return _text(
        record.get("source_id")
    )


def _normalise_pmid(value: Any) -> str:
    """Normalize PubMed identifiers."""

    return re.sub(
        r"^(?:pmid:\s*)",
        "",
        _text(value).lower()
    ).strip()


def _pmid(record: dict) -> str:
    """
    Retrieve PMID from explicit metadata or
    a PubMed provider record.
    """

    value = record.get("pmid")

    if not value and _provider(record).casefold() == "pubmed":
        value = _source_id(record)

    return _normalise_pmid(value)


def _identifier_conflict(
    record_a: dict,
    record_b: dict
) -> bool:
    """
    Detect conflicting known publication identifiers.

    Different DOIs are treated as conflicting identifiers.
    They may represent different versions of a publication.
    """

    doi_a = _normalise_doi(record_a.get("doi"))
    doi_b = _normalise_doi(record_b.get("doi"))

    if doi_a and doi_b and doi_a != doi_b:
        return True

    pmid_a = _pmid(record_a)
    pmid_b = _pmid(record_b)

    if pmid_a and pmid_b and pmid_a != pmid_b:
        return True

    return False


def _title_similarity(
    record_a: dict,
    record_b: dict
) -> float:

    title_a = _normalise_title(record_a.get("title"))
    title_b = _normalise_title(record_b.get("title"))

    if not title_a or not title_b:
        return 0.0

    return SequenceMatcher(
        None,
        title_a,
        title_b
    ).ratio()


def _same_publication(
    record_a: dict,
    record_b: dict,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD
) -> bool:
    """
    Determine whether two records represent
    the same academic publication.

    Conflicting DOIs or PMIDs prevent automatic
    title-based merging.
    """

    doi_a = _normalise_doi(record_a.get("doi"))
    doi_b = _normalise_doi(record_b.get("doi"))

    # DOI is the strongest identifier.
    if doi_a and doi_b:
        return doi_a == doi_b

    # Match explicit or provider-specific PMID.
    pmid_a = _pmid(record_a)
    pmid_b = _pmid(record_b)

    if pmid_a and pmid_b:
        return pmid_a == pmid_b

    # Never automatically merge conflicting identifiers.
    if _identifier_conflict(record_a, record_b):
        return False

    # Check publication year.
    year_a = _publication_year(record_a)
    year_b = _publication_year(record_b)

    if year_a and year_b and year_a != year_b:
        return False

    similarity = _title_similarity(
        record_a,
        record_b
    )

    return similarity >= fuzzy_threshold


def _unique_values(values: list) -> list:
    """Preserve unique values in their original order."""

    result = []
    seen = set()

    for value in values:
        value = _text(value)
        key = value.casefold()

        if value and key not in seen:
            seen.add(key)
            result.append(value)

    return result


def _merge_records(
    existing: dict,
    incoming: dict
) -> dict:
    """
    Merge metadata from confirmed duplicate publications.
    """

    merged = dict(existing)

    # Prefer the longest available abstract.
    old_abstract = _text(merged.get("abstract"))
    new_abstract = _text(incoming.get("abstract"))

    if len(new_abstract) > len(old_abstract):
        merged["abstract"] = incoming.get("abstract")

    # Merge unique authors.
    old_authors = merged.get("authors") or []
    new_authors = incoming.get("authors") or []

    if not isinstance(old_authors, list):
        old_authors = [old_authors]

    if not isinstance(new_authors, list):
        new_authors = [new_authors]

    merged["authors"] = _unique_values(
        old_authors + new_authors
    )

    # Preserve provider-specific information.
    protected_fields = {
        "abstract",
        "authors",
        "source_database",
        "source_id",
        "source_databases",
        "providers",
        "source_ids",
    }

    for key, value in incoming.items():

        if key in protected_fields:
            continue

        if not _has_value(merged.get(key)) and _has_value(value):
            merged[key] = value

    # Preserve provider provenance.
    databases = []

    for record in (existing, incoming):

        groups = [
            record.get("source_databases", []),
            record.get("providers", []),
            [record.get("source_database")]
        ]

        for group in groups:

            if isinstance(group, str):
                group = [group]

            for provider in group or []:
                databases.append(provider)

    databases = _unique_values(databases)

    merged["source_databases"] = databases
    merged["providers"] = list(databases)

    # Preserve identifiers from every provider.
    source_ids = dict(
        existing.get("source_ids") or {}
    )

    source_ids.update(
        incoming.get("source_ids") or {}
    )

    for record in (existing, incoming):

        provider = _provider(record)
        source_id = _source_id(record)

        if provider and source_id:
            source_ids.setdefault(provider, source_id)

    merged["source_ids"] = source_ids

    # Preserve explicit PMID if available.
    if not merged.get("pmid"):
        merged["pmid"] = incoming.get("pmid")

    return merged


def _initialize_provenance(record: dict) -> dict:
    """Initialize provider metadata for a new publication."""

    record = dict(record)

    provider = _provider(record)
    source_id = _source_id(record)

    databases = record.get("source_databases") or []
    providers = record.get("providers") or []

    if isinstance(databases, str):
        databases = [databases]

    if isinstance(providers, str):
        providers = [providers]

    record["source_databases"] = _unique_values(
        databases + providers + [provider]
    )

    record["providers"] = list(
        record["source_databases"]
    )

    source_ids = dict(
        record.get("source_ids") or {}
    )

    if provider and source_id:
        source_ids.setdefault(provider, source_id)

    record["source_ids"] = source_ids

    record.setdefault("possible_duplicate", False)
    record.setdefault("possible_duplicate_with", [])
    record.setdefault("duplicate_review_reason", "")

    return record


def _flag_possible_duplicates(
    publications: list[dict],
    fuzzy_threshold: float
) -> list[dict]:
    """
    Identify similar publications that were not merged
    because their identifiers or metadata conflict.
    """

    for publication in publications:
        publication["possible_duplicate"] = False
        publication["possible_duplicate_with"] = []
        publication["duplicate_review_reason"] = ""

    for i in range(len(publications)):

        for j in range(i + 1, len(publications)):

            first = publications[i]
            second = publications[j]

            similarity = _title_similarity(first, second)

            if similarity < fuzzy_threshold:
                continue

            year_a = _publication_year(first)
            year_b = _publication_year(second)

            if year_a and year_b and year_a != year_b:
                continue

            if not _identifier_conflict(first, second):
                continue

            doi_a = _normalise_doi(first.get("doi"))
            doi_b = _normalise_doi(second.get("doi"))

            pmid_a = _pmid(first)
            pmid_b = _pmid(second)

            reasons = []

            if doi_a and doi_b and doi_a != doi_b:
                reasons.append("Conflicting DOIs")

            if pmid_a and pmid_b and pmid_a != pmid_b:
                reasons.append("Conflicting PMIDs")

            first["possible_duplicate"] = True
            second["possible_duplicate"] = True

            first["possible_duplicate_with"].append(j)
            second["possible_duplicate_with"].append(i)

            reason = "; ".join(reasons)

            first["duplicate_review_reason"] = reason
            second["duplicate_review_reason"] = reason

    return publications


def deduplicate_publications(
    publications: list[dict],
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD
) -> list[dict]:
    """
    Deduplicate publications retrieved from multiple providers.

    Matching:
        1. DOI
        2. PMID
        3. Exact normalized title
        4. Fuzzy title similarity

    Conflicting identifiers are never automatically merged.
    They are retained and flagged for manual review.
    """

    unique_publications = []

    for publication in publications or []:

        if not isinstance(publication, dict):
            continue

        if not _text(publication.get("title")):
            continue

        publication = _initialize_provenance(publication)

        match_index = None

        for index, existing in enumerate(unique_publications):

            if _same_publication(
                existing,
                publication,
                fuzzy_threshold
            ):
                match_index = index
                break

        if match_index is None:

            unique_publications.append(publication)

        else:

            unique_publications[match_index] = _merge_records(
                unique_publications[match_index],
                publication
            )

    return _flag_possible_duplicates(
        unique_publications,
        fuzzy_threshold
    )


# Backward compatibility.
def deduplicate_sources(
    sources: list[dict]
) -> list[dict]:

    return deduplicate_publications(sources)
