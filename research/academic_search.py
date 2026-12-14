
import logging
import time

from research.query_builder import build_research_queries

from research.providers.common import (
    clean_text,
    AcademicProviderError,
    ProviderNotConfiguredError,
)

from research.providers.openalex import search_openalex
from research.providers.pubmed import search_pubmed
from research.providers.europe_pmc import search_europe_pmc
from research.providers.crossref import search_crossref
from research.providers.frontiers import search_frontiers
from research.providers.sciencedirect import search_sciencedirect
from research.providers.scopus import search_scopus

from research.deduplication import deduplicate_publications
from research.relevance import rank_publications
from research.result_formatter import format_publications


logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

PROVIDER_COOLDOWN_SECONDS = 60


# ============================================================
# ACADEMIC PROVIDERS
# ============================================================

PROVIDERS = {
    "openalex": search_openalex,
    "pubmed": search_pubmed,
    "europe_pmc": search_europe_pmc,
    "crossref": search_crossref,
    "frontiers": search_frontiers,
    "sciencedirect": search_sciencedirect,
    "scopus": search_scopus,
}


DEFAULT_PROVIDERS = (
    "openalex",
    "pubmed",
    "europe_pmc",
    "crossref",
)


# ============================================================
# PROVIDER VALIDATION
# ============================================================

def _validate_databases(databases):
    """Validate and normalize provider names."""

    if databases is None:
        databases = DEFAULT_PROVIDERS

    selected = []

    for database in databases:

        database = clean_text(database).lower()

        if database not in PROVIDERS:
            raise ValueError(
                f"Unknown academic database: {database}"
            )

        if database not in selected:
            selected.append(database)

    if not selected:
        raise ValueError(
            "Select at least one academic database."
        )

    return selected


# ============================================================
# OVERALL SEARCH STATUS
# ============================================================

def _overall_status(provider_status):
    """Determine the overall status of a search."""

    if not provider_status:
        return "no_results"

    statuses = [
        item["status"]
        for item in provider_status.values()
    ]

    has_results = any(
        item["result_count"] > 0
        for item in provider_status.values()
    )

    has_errors = any(
        status in {
            "failed",
            "partial",
            "not_configured",
            "rate_limited",
        }
        for status in statuses
    )

    if has_results:
        return "partial" if has_errors else "success"

    if has_errors:
        return "failed"

    return "no_results"


# ============================================================
# PROVIDER SEARCH EXECUTION
# ============================================================

def _run_provider_search(
    database: str,
    query: str,
    limit: int,
    cooldowns: dict | None = None,
) -> dict:
    """
    Execute one provider search and standardize its status.

    A provider that exhausts its retries after HTTP 429
    receives a temporary cooldown.

    Other providers continue operating normally.
    """

    search_function = PROVIDERS[database]

    if cooldowns is None:
        cooldowns = {}

    current_time = time.monotonic()

    # --------------------------------------------------------
    # CHECK PROVIDER COOLDOWN
    # --------------------------------------------------------

    cooldown_until = cooldowns.get(database)

    if cooldown_until and current_time < cooldown_until:

        remaining_seconds = max(
            0,
            int(cooldown_until - current_time),
        )

        message = (
            f"{database} temporarily skipped because of "
            f"HTTP 429 rate limiting. "
            f"Cooldown remaining: approximately "
            f"{remaining_seconds} seconds."
        )

        logger.warning(message)

        return {
            "status": "rate_limited",
            "result_count": 0,
            "results": [],
            "error": message,
        }

    # --------------------------------------------------------
    # EXECUTE PROVIDER SEARCH
    # --------------------------------------------------------

    try:

        logger.info(
            "Searching academic provider: %s | Query: %s",
            database,
            query,
        )

        results = search_function(
            query=query,
            limit=limit,
        )

        if not isinstance(results, list):
            raise AcademicProviderError(
                f"{database} returned an invalid result structure."
            )

        logger.info(
            "Provider completed: %s | Results: %s",
            database,
            len(results),
        )

        return {
            "status": "success" if results else "no_results",
            "result_count": len(results),
            "results": results,
            "error": None,
        }

    except ProviderNotConfiguredError as exc:

        logger.warning(
            "%s is not configured: %s",
            database,
            exc,
        )

        return {
            "status": "not_configured",
            "result_count": 0,
            "results": [],
            "error": str(exc),
        }

    except AcademicProviderError as exc:

        status_code = getattr(
            exc,
            "status_code",
            None,
        )

        # ----------------------------------------------------
        # HANDLE HTTP 429
        # ----------------------------------------------------

        if status_code == 429:

            cooldown_until = (
                time.monotonic()
                + PROVIDER_COOLDOWN_SECONDS
            )

            cooldowns[database] = cooldown_until

            logger.warning(
                "Provider rate limited: %s | "
                "Cooldown: %s seconds",
                database,
                PROVIDER_COOLDOWN_SECONDS,
            )

            return {
                "status": "rate_limited",
                "result_count": 0,
                "results": [],
                "error": str(exc),
            }

        # ----------------------------------------------------
        # HANDLE OTHER PROVIDER ERRORS
        # ----------------------------------------------------

        logger.warning(
            "Academic provider failed: %s | %s",
            database,
            exc,
        )

        return {
            "status": "failed",
            "result_count": 0,
            "results": [],
            "error": str(exc),
        }

    except Exception as exc:

        logger.exception(
            "Unexpected error from provider: %s",
            database,
        )

        return {
            "status": "failed",
            "result_count": 0,
            "results": [],
            "error": str(exc),
        }


# ============================================================
# PUBLICATION PROCESSING
# ============================================================

def _process_publications(
    publications: list[dict],
    query: str | None = None,
    document_analysis: dict | None = None,
) -> list[dict]:
    """
    Deduplicate, rank and format publications.

    Processing order:
    1. Merge duplicate records.
    2. Rank unique publications.
    3. Standardize the output.
    """

    unique_publications = deduplicate_publications(
        publications
    )

    ranked_publications = rank_publications(
        unique_publications,
        document_analysis=document_analysis,
        query=query,
    )

    formatted_publications = format_publications(
        ranked_publications
    )

    return formatted_publications


# ============================================================
# PROVIDER STATUS AGGREGATION
# ============================================================

def _aggregate_provider_status(
    combined_status: dict,
    provider: str,
    provider_result: dict,
):
    """
    Aggregate provider performance across multiple queries.

    Tracks:
    - Total attempts
    - Successful attempts
    - Failed attempts
    - Rate-limited attempts
    - Not-configured attempts
    - No-result attempts
    - Total raw result count
    - Unique error messages
    """

    current = combined_status.setdefault(
        provider,
        {
            "status": "no_results",
            "result_count": 0,
            "attempts": 0,
            "successful_attempts": 0,
            "failed_attempts": 0,
            "rate_limited_attempts": 0,
            "not_configured_attempts": 0,
            "no_result_attempts": 0,
            "errors": [],
        },
    )

    current["attempts"] += 1

    current["result_count"] += (
        provider_result["result_count"]
    )

    status = provider_result["status"]

    if status == "success":

        current["successful_attempts"] += 1

    elif status == "failed":

        current["failed_attempts"] += 1

    elif status == "rate_limited":

        current["rate_limited_attempts"] += 1

    elif status == "not_configured":

        current["not_configured_attempts"] += 1

    elif status == "no_results":

        current["no_result_attempts"] += 1

    # --------------------------------------------------------
    # RECORD ERRORS WITHOUT DUPLICATION
    # --------------------------------------------------------

    error = provider_result.get("error")

    if error and error not in current["errors"]:

        current["errors"].append(error)

    # --------------------------------------------------------
    # DETERMINE FINAL PROVIDER STATUS
    # --------------------------------------------------------

    has_success = (
        current["successful_attempts"] > 0
    )

    has_failures = (
        current["failed_attempts"] > 0
        or current["rate_limited_attempts"] > 0
    )

    has_configuration_errors = (
        current["not_configured_attempts"] > 0
    )

    if has_success:

        if has_failures or has_configuration_errors:

            current["status"] = "partial"

        else:

            current["status"] = "success"

    elif has_failures:

        current["status"] = "failed"

    elif has_configuration_errors:

        current["status"] = "not_configured"

    else:

        current["status"] = "no_results"


# ============================================================
# MANUAL ACADEMIC SEARCH
# ============================================================

def search_academic_sources(
    query: str,
    limit: int = 10,
    databases: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """
    Search multiple academic databases.

    Parameters
    ----------
    query:
        User's research question or search phrase.

    limit:
        Maximum results requested from each provider.

    databases:
        Provider names to search.

    Returns
    -------
    dict:
        Standardized search results and provider status.
    """

    query = clean_text(query)

    if not query:
        raise ValueError(
            "A research query is required."
        )

    limit = min(max(int(limit), 1), 100)

    selected = _validate_databases(databases)

    all_sources = []

    provider_status = {}

    # One cooldown registry per search operation.
    cooldowns = {}

    logger.info(
        "Starting manual academic search | "
        "Providers: %s | Query: %s",
        selected,
        query,
    )

    for database in selected:

        result = _run_provider_search(
            database=database,
            query=query,
            limit=limit,
            cooldowns=cooldowns,
        )

        all_sources.extend(
            result["results"]
        )

        provider_status[database] = {
            "status": result["status"],
            "result_count": result["result_count"],
            "attempts": 1,
            "successful_attempts": (
                1 if result["status"] == "success" else 0
            ),
            "failed_attempts": (
                1 if result["status"] == "failed" else 0
            ),
            "rate_limited_attempts": (
                1 if result["status"] == "rate_limited" else 0
            ),
            "not_configured_attempts": (
                1 if result["status"] == "not_configured" else 0
            ),
            "no_result_attempts": (
                1 if result["status"] == "no_results" else 0
            ),
            "error": result["error"],
            "errors": (
                [result["error"]]
                if result["error"]
                else []
            ),
        }

    processed_sources = _process_publications(
        publications=all_sources,
        query=query,
    )

    overall_status = _overall_status(
        provider_status
    )

    logger.info(
        "Manual academic search completed | "
        "Status: %s | Raw publications: %s | "
        "Unique publications: %s",
        overall_status,
        len(all_sources),
        len(processed_sources),
    )

    return {
        "status": overall_status,
        "query": query,
        "databases_searched": selected,
        "provider_status": provider_status,
        "result_count": len(processed_sources),
        "sources": processed_sources,
    }


# ============================================================
# DOCUMENT-BASED AUTOMATIC ACADEMIC SEARCH
# ============================================================

def search_from_document(
    document_analysis: dict,
    max_queries: int = 5,
    results_per_query: int = 5,
    databases: tuple[str, ...] | list[str] | None = None,
    research_prompt: str | None = None,
) -> dict:
    """
    Search academic publications using document analysis and,
    optionally, the user's research question.

    The optional research_prompt is appended to the signature to
    preserve existing positional and keyword callers.

    For manual searches without an uploaded document, pass an
    empty dictionary as document_analysis and a research_prompt.

    Generates queries, searches selected providers, applies
    provider cooldowns, aggregates status, deduplicates, ranks,
    and formats the publication records.
    """

    if not isinstance(document_analysis, dict):

        raise ValueError(
            "Document analysis must be a dictionary."
        )

    max_queries = min(
        max(int(max_queries), 1),
        20,
    )

    results_per_query = min(
        max(int(results_per_query), 1),
        100,
    )

    selected = _validate_databases(databases)

    # Normalize optional user prompt for query building and ranking.
    if research_prompt is not None and not isinstance(research_prompt, str):
        raise ValueError("research_prompt must be a string or None.")

    research_prompt = clean_text(research_prompt or "") or None

    # --------------------------------------------------------
    # GENERATE RESEARCH QUERIES
    # --------------------------------------------------------

    queries = build_research_queries(
        document_analysis=document_analysis,
        max_queries=max_queries,
        research_prompt=research_prompt,
    )

    # Normalize and remove blank or duplicate queries.
    normalized_queries = []

    for query in queries or []:

        query = clean_text(query)

        if query and query not in normalized_queries:

            normalized_queries.append(query)

        if len(normalized_queries) >= max_queries:

            break

    queries = normalized_queries

    if not queries:

        logger.warning(
            "No academic search queries generated "
            "from document analysis."
        )

        return {
            "status": "no_queries",
            "queries": [],
            "result_count": 0,
            "sources": [],
            "query_results": [],
            "provider_status": {},
        }

    # --------------------------------------------------------
    # INITIALIZE SEARCH STATE
    # --------------------------------------------------------

    all_sources = []

    query_results = []

    combined_provider_status = {}

    # Shared cooldown registry across all generated queries.
    cooldowns = {}

    logger.info(
        "Starting automatic academic search | "
        "Queries: %s | Providers: %s",
        len(queries),
        selected,
    )

    # --------------------------------------------------------
    # SEARCH EACH GENERATED QUERY
    # --------------------------------------------------------

    for index, query in enumerate(queries):

        logger.info(
            "Automatic academic search %s/%s: %s",
            index + 1,
            len(queries),
            query,
        )

        query_sources = []

        query_provider_status = {}

        for database in selected:

            result = _run_provider_search(
                database=database,
                query=query,
                limit=results_per_query,
                cooldowns=cooldowns,
            )

            query_sources.extend(
                result["results"]
            )

            _aggregate_provider_status(
                combined_provider_status,
                database,
                result,
            )

            query_provider_status[database] = {
                "status": result["status"],
                "result_count": result["result_count"],
                "error": result["error"],
            }

        all_sources.extend(query_sources)

        query_results.append({
            "query": query,
            "status": _overall_status(
                query_provider_status
            ),
            "result_count": len(query_sources),
            "provider_status": query_provider_status,
        })

    # --------------------------------------------------------
    # DEDUPLICATE, RANK AND FORMAT PUBLICATIONS
    # --------------------------------------------------------

    processed_sources = _process_publications(
        publications=all_sources,
        query=research_prompt,
        document_analysis=document_analysis,
    )

    overall_status = _overall_status(
        combined_provider_status
    )

    # --------------------------------------------------------
    # SEARCH SUMMARY
    # --------------------------------------------------------

    logger.info(
        "Automatic academic search completed | "
        "Status: %s | Queries: %s | "
        "Raw publications: %s | "
        "Unique publications: %s",
        overall_status,
        len(queries),
        len(all_sources),
        len(processed_sources),
    )

    for provider, status in combined_provider_status.items():

        logger.info(
            "Provider summary | %s | Status: %s | "
            "Attempts: %s | Successful: %s | "
            "Failed: %s | Rate limited: %s | "
            "Results: %s",
            provider,
            status["status"],
            status["attempts"],
            status["successful_attempts"],
            status["failed_attempts"],
            status["rate_limited_attempts"],
            status["result_count"],
        )

    return {
        "status": overall_status,
        "queries": queries,
        "query_results": query_results,
        "provider_status": combined_provider_status,
        "result_count": len(processed_sources),
        "sources": processed_sources,
    }
