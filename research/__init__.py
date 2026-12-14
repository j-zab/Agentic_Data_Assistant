"""
SymbioVector Research Package.

Provides:
- Automatic academic literature discovery.
- Manual academic literature search.
- Multi-provider search coordination.
- Publication metadata normalisation.
- Research source deduplication.
"""

from research.academic_search import (
    search_academic_sources,
    search_from_document,
)

from research.query_builder import (
    build_research_queries,
)

__all__ = [
    "search_academic_sources",
    "search_from_document",
    "build_research_queries",
]