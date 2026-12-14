
"""
Academic publication result formatter
for the SymbioVector research system.
"""

import json
import re
from html import unescape
from html.parser import HTMLParser
from typing import Any


# ============================================================
# PUBLICATION FIELDS
# ============================================================

PUBLICATION_FIELDS = (

    "source_database",
    "source_id",
    "title",
    "authors",
    "publication_year",
    "publication_date",
    "journal",
    "abstract",
    "doi",
    "url",
    "open_access",
    "cited_by_count",
    "type",

    "source_databases",
    "providers",
    "source_ids",

    "pmid",

    "relevance_score",
    "relevance_percentage",
    "relevance_category",
    "relevance_breakdown",
    "relevance_weighted_breakdown",
    "relevance_diagnostics",

    "possible_duplicate",
    "possible_duplicate_with",
    "duplicate_review_reason",
)


# ============================================================
# HTML CLEANING
# ============================================================

class _HTMLTextExtractor(HTMLParser):
    """Extract readable text from HTML content."""

    BLOCK_TAGS = {
        "p", "div", "br", "h1", "h2", "h3",
        "h4", "h5", "h6", "li", "tr",
        "section", "article"
    }

    IGNORED_TAGS = {
        "script", "style", "noscript"
    }

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.parts = []
        self.ignore_depth = 0

    def handle_starttag(self, tag, attrs):

        if tag in self.IGNORED_TAGS:
            self.ignore_depth += 1
            return

        if self.ignore_depth:
            return

        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag):

        if tag in self.IGNORED_TAGS:
            self.ignore_depth = max(
                0,
                self.ignore_depth - 1
            )
            return

        if self.ignore_depth:
            return

        if tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):

        if not self.ignore_depth:
            self.parts.append(data)

    def get_text(self):

        return " ".join(self.parts)


def clean_html(value: Any) -> str:
    """
    Remove HTML markup and decode HTML entities.

    Example:
        <h4>Background</h4> Mosquitoes transmit...
    becomes:
        Background Mosquitoes transmit...
    """

    if value is None:
        return ""

    text = str(value)

    text = unescape(text)

    try:

        parser = _HTMLTextExtractor()

        parser.feed(text)
        parser.close()

        text = parser.get_text()

    except Exception:

        # Fallback for malformed provider HTML.
        text = re.sub(
            r"<[^>]+>",
            " ",
            text
        )

    text = unescape(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# BASIC NORMALIZATION
# ============================================================

def _normalize_authors(value: Any) -> list:
    """Normalize author metadata."""

    if value is None:
        return []

    if isinstance(value, str):

        value = [value]

    elif not isinstance(value, (list, tuple, set)):

        value = [value]

    authors = []
    seen = set()

    for author in value:

        if isinstance(author, dict):

            author = (
                author.get("name")
                or author.get("display_name")
                or author.get("full_name")
                or ""
            )

        author = clean_html(author)

        key = author.casefold()

        if author and key not in seen:

            seen.add(key)
            authors.append(author)

    return authors


def _normalize_string_list(value: Any) -> list:
    """Normalize lists of provider names and identifiers."""

    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    elif not isinstance(value, (list, tuple, set)):
        value = [value]

    result = []
    seen = set()

    for item in value:

        item = clean_html(item)

        key = item.casefold()

        if item and key not in seen:

            seen.add(key)
            result.append(item)

    return result


def _publication_year(publication: dict):
    """
    Extract a year from existing publication metadata.

    Does not invent a publication year.
    """

    value = publication.get("publication_year")

    if value is not None and str(value).strip():

        match = re.search(
            r"\b(?:19|20)\d{2}\b",
            str(value)
        )

        if match:
            return int(match.group(0))

    publication_date = publication.get(
        "publication_date"
    )

    if publication_date:

        match = re.search(
            r"\b(?:19|20)\d{2}\b",
            str(publication_date)
        )

        if match:
            return int(match.group(0))

    return None


def _normalize_source_ids(value: Any) -> dict:
    """Normalize provider-specific identifiers."""

    if not isinstance(value, dict):
        return {}

    return {
        clean_html(provider): clean_html(source_id)
        for provider, source_id in value.items()
        if clean_html(provider) and clean_html(source_id)
    }


def _json_value(value: Any) -> str:
    """Serialize nested metadata for CSV export."""

    if value is None:
        return ""

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str
    )


# ============================================================
# SINGLE PUBLICATION FORMATTER
# ============================================================

def format_publication(
    publication: dict
) -> dict:
    """
    Normalize a single publication record.

    Preserve additional fields supplied by providers.
    """

    record = dict(publication or {})

    # --------------------------------------------------------
    # ENSURE EXPECTED FIELDS EXIST
    # --------------------------------------------------------

    for field in PUBLICATION_FIELDS:

        if field in record:
            continue

        if field in {
            "authors",
            "source_databases",
            "providers",
            "possible_duplicate_with",
        }:

            record[field] = []

        elif field in {
            "source_ids",
            "relevance_breakdown",
            "relevance_weighted_breakdown",
            "relevance_diagnostics",
        }:

            record[field] = {}

        elif field in {
            "open_access",
            "cited_by_count",
            "publication_year",
            "relevance_score",
            "relevance_percentage",
        }:

            record[field] = None

        elif field == "possible_duplicate":

            record[field] = False

        else:

            record[field] = ""

    # --------------------------------------------------------
    # CLEAN TEXT FIELDS
    # --------------------------------------------------------

    for field in (
        "title",
        "journal",
        "abstract",
        "doi",
        "url",
        "publication_date",
        "source_database",
        "source_id",
        "type",
        "pmid",
        "duplicate_review_reason",
    ):

        if record.get(field) is not None:

            record[field] = clean_html(
                record[field]
            )

    # --------------------------------------------------------
    # AUTHORS
    # --------------------------------------------------------

    record["authors"] = _normalize_authors(
        record.get("authors")
    )

    # --------------------------------------------------------
    # PUBLICATION YEAR
    # --------------------------------------------------------

    record["publication_year"] = _publication_year(
        record
    )

    # --------------------------------------------------------
    # PROVIDER INFORMATION
    # --------------------------------------------------------

    databases = _normalize_string_list(
        record.get("source_databases")
    )

    providers = _normalize_string_list(
        record.get("providers")
    )

    primary_provider = clean_html(
        record.get("source_database")
    )

    combined_providers = _normalize_string_list(
        databases + providers + [primary_provider]
    )

    record["source_databases"] = combined_providers

    record["providers"] = list(
        combined_providers
    )

    # --------------------------------------------------------
    # PROVIDER IDENTIFIERS
    # --------------------------------------------------------

    record["source_ids"] = _normalize_source_ids(
        record.get("source_ids")
    )

    if primary_provider and record.get("source_id"):

        record["source_ids"].setdefault(
            primary_provider,
            record["source_id"]
        )

    # --------------------------------------------------------
    # RELEVANCE METADATA
    # --------------------------------------------------------

    for field in (
        "relevance_breakdown",
        "relevance_weighted_breakdown",
        "relevance_diagnostics",
    ):

        if not isinstance(record.get(field), dict):
            record[field] = {}

    if record.get("relevance_score") is not None:

        record["relevance_score"] = round(
            float(record["relevance_score"]),
            4
        )

    if record.get("relevance_percentage") is not None:

        record["relevance_percentage"] = round(
            float(record["relevance_percentage"]),
            2
        )

    # --------------------------------------------------------
    # DUPLICATE REVIEW METADATA
    # --------------------------------------------------------

    record["possible_duplicate"] = bool(
        record.get("possible_duplicate")
    )

    duplicate_indexes = record.get(
        "possible_duplicate_with"
    )

    if not isinstance(duplicate_indexes, list):
        duplicate_indexes = []

    record["possible_duplicate_with"] = duplicate_indexes

    return record


# ============================================================
# MULTIPLE PUBLICATIONS
# ============================================================

def format_publications(
    publications: list[dict]
) -> list[dict]:
    """Format a collection of academic publications."""

    formatted = []

    for publication in publications or []:

        if not isinstance(publication, dict):
            continue

        formatted.append(
            format_publication(publication)
        )

    return formatted


# ============================================================
# CSV EXPORT
# ============================================================

def publications_to_export_records(
    publications: list[dict]
) -> list[dict]:
    """
    Convert publication records into CSV-friendly dictionaries.

    Nested structures are serialized as JSON strings.
    Missing values remain empty rather than being fabricated.
    """

    rows = []

    formatted = format_publications(
        publications
    )

    for publication in formatted:

        row = dict(publication)

        # Authors.
        row["authors"] = "; ".join(
            row.get("authors") or []
        )

        # Provider names.
        row["source_databases"] = "; ".join(
            row.get("source_databases") or []
        )

        row["providers"] = "; ".join(
            row.get("providers") or []
        )

        # Provider-specific identifiers.
        row["source_ids"] = _json_value(
            row.get("source_ids")
        )

        # Relevance breakdowns.
        row["relevance_breakdown"] = _json_value(
            row.get("relevance_breakdown")
        )

        row["relevance_weighted_breakdown"] = _json_value(
            row.get("relevance_weighted_breakdown")
        )

        row["relevance_diagnostics"] = _json_value(
            row.get("relevance_diagnostics")
        )

        # Duplicate review.
        row["possible_duplicate_with"] = "; ".join(
            str(index)
            for index in row.get(
                "possible_duplicate_with",
                []
            )
        )

        rows.append(row)

    return rows
