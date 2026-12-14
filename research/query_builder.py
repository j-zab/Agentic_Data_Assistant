
import re
from collections.abc import Iterable
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

MAX_SEARCH_QUERIES = 5
MAX_QUERY_LENGTH = 220
MIN_QUERY_LENGTH = 5
NEAR_DUPLICATE_THRESHOLD = 0.82

# Fields are processed according to their usefulness
# for constructing academic literature search queries.
FIELD_PRIORITY = (
    "main_topics",
    "key_findings",
    "methodology",
    "important_data",
    "overview",
)

LOW_INFORMATION_PHRASES = {
    "the study",
    "this study",
    "the research",
    "this research",
    "the document",
    "this document",
    "the paper",
    "this paper",
    "the findings",
    "the results",
    "research methodology",
    "study methodology",
    "methodology",
    "overview",
    "background",
    "introduction",
    "conclusion",
    "results",
    "discussion",
    "not specified",
    "not available",
    "not applicable",
    "none",
    "unknown",
}

# These are conversational instructions, not scientific
# search terms.
RESEARCH_REQUEST_PREFIX = re.compile(
    r"^(?:"
    r"please\s+|"
    r"can you\s+|"
    r"could you\s+|"
    r"i want you to\s+"
    r")*"
    r"(?:"
    r"find|search for|search|look for|"
    r"identify|retrieve|locate|show me|"
    r"provide|list"
    r")"
    r"\s+",
    re.IGNORECASE,
)

RESEARCH_DESCRIPTION_PREFIX = re.compile(
    r"^(?:(?:recent|latest|new|published|"
    r"peer-reviewed|relevant|academic)\s+)*"
    r"(?:(?:research\s+)?"
    r"(?:studies|articles|papers|publications|"
    r"literature|research|evidence)"
    r"(?:\s+(?:about|on|regarding|related to|"
    r"concerning|using|that use|which use))?"
    r"\s+)?",
    re.IGNORECASE,
)

# Remove trailing conversation instructions, but preserve
# the scientific focus of the requested search.
RESEARCH_INSTRUCTION_SPLIT = re.compile(
    r"\s+(?:and\s+)?(?:"
    r"compare (?:them|their findings|the findings|"
    r"the methods|their methods|these studies)|"
    r"summarize (?:them|their findings|the findings)|"
    r"provide (?:citations|references|links|abstracts)|"
    r"give me (?:citations|references|links|abstracts)"
    r")\b",
    re.IGNORECASE,
)

GENERIC_DOCUMENT_REFERENCES = {
    "this document",
    "the document",
    "my document",
    "the uploaded document",
    "this paper",
    "the paper",
    "my paper",
    "this study",
    "the study",
    "the uploaded file",
    "my uploaded file",
    "these findings",
    "the findings",
    "this research",
    "the research",
    "related studies",
    "similar studies",
    "similar research",
    "related research",
}


# ============================================================
# BASIC QUERY CLEANING
# ============================================================

def clean_query(value: Any) -> str:
    """
    Convert a value into a normalized single-line query.

    Preserve scientific terminology, including species names,
    abbreviations, punctuation within terms, and numbers.
    """

    if value is None:
        return ""

    value = str(value)

    value = value.replace("\x00", " ")

    value = re.sub(
        r"[\r\n\t]+",
        " ",
        value,
    )

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip(" \t\r\n,;:.-")


# ============================================================
# NORMALIZE VALUES INTO LISTS
# ============================================================

def as_list(value: Any) -> list:
    """
    Normalize supported values into a list.

    Handles:
    - None
    - Strings
    - Lists and tuples
    - Dictionaries
    - Other iterable values
    """

    if value is None:
        return []

    if isinstance(value, str):
        return [value] if value.strip() else []

    if isinstance(value, dict):

        preferred_keys = (
            "topic",
            "name",
            "title",
            "description",
            "finding",
            "method",
            "value",
            "text",
        )

        values = []

        for key in preferred_keys:

            item = value.get(key)

            if item is not None:
                values.extend(as_list(item))

        if values:
            return values

        values = []

        for item in value.values():
            values.extend(as_list(item))

        return values

    if isinstance(value, (list, tuple, set)):
        return list(value)

    if isinstance(value, Iterable):

        try:
            return list(value)

        except TypeError:
            return []

    return [value]


# ============================================================
# QUERY COMPARISON
# ============================================================

def _normalize_for_comparison(value: str) -> str:
    """
    Normalize a query for duplicate comparison.
    """

    value = clean_query(value).lower()

    value = re.sub(
        r"[^\w\s-]",
        " ",
        value,
    )

    return re.sub(
        r"\s+",
        " ",
        value,
    ).strip()


def _tokens(value: str) -> set[str]:
    """
    Extract tokens for similarity calculation.
    """

    normalized = _normalize_for_comparison(value)

    return {
        token
        for token in normalized.split()
        if len(token) > 1
    }


def _jaccard_similarity(
    first: str,
    second: str,
) -> float:
    """
    Calculate token-level Jaccard similarity.
    """

    first_tokens = _tokens(first)
    second_tokens = _tokens(second)

    if not first_tokens or not second_tokens:
        return 0.0

    intersection = len(
        first_tokens & second_tokens
    )

    union = len(
        first_tokens | second_tokens
    )

    return (
        intersection / union
        if union
        else 0.0
    )


# ============================================================
# INFORMATION QUALITY
# ============================================================

def _is_low_information(value: str) -> bool:
    """
    Reject generic phrases unlikely to help retrieval.
    """

    normalized = _normalize_for_comparison(value)

    if not normalized:
        return True

    if normalized in LOW_INFORMATION_PHRASES:
        return True

    if normalized in GENERIC_DOCUMENT_REFERENCES:
        return True

    if len(_tokens(normalized)) < 2:
        return True

    return False


# ============================================================
# LENGTH CONTROL
# ============================================================

def _limit_query_length(value: str) -> str:
    """
    Shorten a query without cutting a word in half.
    """

    value = clean_query(value)

    if len(value) <= MAX_QUERY_LENGTH:
        return value

    shortened = value[:MAX_QUERY_LENGTH]

    if " " in shortened:
        shortened = shortened.rsplit(" ", 1)[0]

    return clean_query(shortened)


# ============================================================
# SPLIT DOCUMENT TEXT INTO PHRASES
# ============================================================

def _split_into_phrases(value: str) -> list[str]:
    """
    Extract candidate academic search phrases.

    Split long text at sentence boundaries, semicolons,
    bullet separators, and spaced vertical bars.
    """

    value = clean_query(value)

    if not value:
        return []

    # Corrected regex from the original implementation.
    parts = re.split(
        r"(?<=[.!?])\s+|[;•]\s*|\s+\|\s+",
        value,
    )

    phrases = []

    for part in parts:

        phrase = clean_query(part)

        if not phrase:
            continue

        phrase = re.sub(
            r"^(?:the study|this study|"
            r"the research|this research)"
            r"\s+(?:focuses on|investigates|"
            r"examines|explores|evaluates)"
            r"\s+",
            "",
            phrase,
            flags=re.IGNORECASE,
        )

        phrase = _limit_query_length(phrase)

        if _is_low_information(phrase):
            continue

        if len(phrase) < MIN_QUERY_LENGTH:
            continue

        phrases.append(phrase)

    return phrases


# ============================================================
# COLLECT DOCUMENT FIELD PHRASES
# ============================================================

def _collect_field_phrases(
    document_analysis: dict,
) -> dict[str, list[str]]:
    """
    Extract usable phrases from document analysis fields.
    """

    collected = {}

    for field in FIELD_PRIORITY:

        values = as_list(
            document_analysis.get(field)
        )

        phrases = []

        for value in values:

            nested_values = as_list(value)

            for item in nested_values:

                if not isinstance(
                    item,
                    (str, int, float),
                ):
                    continue

                phrases.extend(
                    _split_into_phrases(str(item))
                )

        collected[field] = phrases

    return collected


# ============================================================
# EXTRACT USER RESEARCH FOCUS
# ============================================================

def _extract_research_focus(
    research_prompt: str | None,
) -> str:
    """
    Extract the scientific search focus from a user's
    conversational request.

    Example:
        Find recent studies on machine learning for
        mosquito classification and compare their methods.

    Result:
        machine learning for mosquito classification

    Generic requests such as:
        Find related studies about this document

    are not treated as independently meaningful queries.
    The document analysis supplies the topic instead.

    This is a rule-based first implementation, not a
    complete natural-language query parser.
    """

    prompt = clean_query(research_prompt)

    if not prompt:
        return ""

    prompt = RESEARCH_INSTRUCTION_SPLIT.split(
        prompt,
        maxsplit=1,
    )[0]

    prompt = RESEARCH_REQUEST_PREFIX.sub(
        "",
        prompt,
        count=1,
    )

    prompt = RESEARCH_DESCRIPTION_PREFIX.sub(
        "",
        prompt,
        count=1,
    )

    prompt = re.sub(
        r"^(?:about|on|regarding|concerning|"
        r"related to|similar to|using)\s+",
        "",
        prompt,
        flags=re.IGNORECASE,
    )

    prompt = re.sub(
        r"\s+(?:please|for me)$",
        "",
        prompt,
        flags=re.IGNORECASE,
    )

    # Remove common references to the uploaded document
    # when they appear at the end of the request.
    prompt = re.sub(
        r"\s+(?:related to|similar to|about|on|"
        r"regarding|from|in)\s+"
        r"(?:my|this|the|the uploaded)\s+"
        r"(?:document|paper|file|study)$",
        "",
        prompt,
        flags=re.IGNORECASE,
    )

    prompt = _limit_query_length(prompt)

    if _is_low_information(prompt):
        return ""

    return prompt


# ============================================================
# ADD CANDIDATE WITHOUT DUPLICATES
# ============================================================

def _add_candidate(
    candidates: list[str],
    candidate: Any,
) -> None:
    """
    Add an informative query when it is not a duplicate
    or near-duplicate of an existing candidate.
    """

    phrase = _limit_query_length(
        clean_query(candidate)
    )

    if not phrase:
        return

    if len(phrase) < MIN_QUERY_LENGTH:
        return

    if _is_low_information(phrase):
        return

    normalized = _normalize_for_comparison(phrase)

    for existing in candidates:

        existing_normalized = (
            _normalize_for_comparison(existing)
        )

        if normalized == existing_normalized:
            return

        similarity = _jaccard_similarity(
            phrase,
            existing,
        )

        if similarity >= NEAR_DUPLICATE_THRESHOLD:
            return

    candidates.append(phrase)


# ============================================================
# COMBINE DOCUMENT TOPICS AND FINDINGS
# ============================================================

def _build_combined_candidates(
    field_phrases: dict[str, list[str]],
) -> list[str]:
    """
    Generate combinations from actual document content.

    No new organisms, findings, or methodologies are
    introduced.
    """

    combined = []

    topics = field_phrases.get(
        "main_topics",
        [],
    )

    findings = field_phrases.get(
        "key_findings",
        [],
    )

    methods = field_phrases.get(
        "methodology",
        [],
    )

    for topic in topics[:3]:

        for finding in findings[:2]:

            if (
                len(topic) <= 100
                and len(finding) <= 100
            ):

                combined.append(
                    f"{topic}: {finding}"
                )

    for topic in topics[:3]:

        for method in methods[:2]:

            if (
                len(topic) <= 100
                and len(method) <= 90
            ):

                combined.append(
                    f"{topic} {method}"
                )

    return combined


# ============================================================
# COMBINE USER RESEARCH FOCUS WITH DOCUMENT TOPICS
# ============================================================

def _build_prompt_candidates(
    research_focus: str,
    field_phrases: dict[str, list[str]],
) -> list[str]:
    """
    Build context-aware queries using the user's explicit
    research focus and the uploaded document's main topics.

    Keep the original focus as one query, then produce
    a small number of contextual combinations.
    """

    if not research_focus:
        return []

    candidates = [research_focus]

    topics = field_phrases.get(
        "main_topics",
        [],
    )

    for topic in topics[:3]:

        if len(topic) > 100:
            continue

        # Avoid repeating a topic already fully expressed
        # in the user prompt.
        focus_tokens = _tokens(research_focus)
        topic_tokens = _tokens(topic)

        if topic_tokens and topic_tokens.issubset(
            focus_tokens
        ):
            continue

        combined = (
            f"{research_focus} {topic}"
        )

        if len(combined) <= MAX_QUERY_LENGTH:
            candidates.append(combined)

    return candidates


# ============================================================
# MAIN QUERY BUILDER
# ============================================================

def build_research_queries(
    document_analysis: dict | None,
    max_queries: int = MAX_SEARCH_QUERIES,
    research_prompt: str | None = None,
) -> list[str]:
    """
    Build prioritized academic search queries.

    Supports:
    1. Automatic document-based academic searching.
    2. User-directed research using uploaded documents.
    3. Manual research prompts without uploaded documents.

    Backward-compatible usage:
        build_research_queries(document_analysis)

    New usage:
        build_research_queries(
            document_analysis,
            max_queries=5,
            research_prompt=user_question,
        )
    """

    if not isinstance(document_analysis, dict):
        document_analysis = {}

    try:

        requested_limit = int(max_queries)

    except (TypeError, ValueError):

        requested_limit = MAX_SEARCH_QUERIES

    requested_limit = max(
        1,
        min(requested_limit, 20),
    )

    # --------------------------------------------------------
    # STEP 1: EXTRACT DOCUMENT INFORMATION
    # --------------------------------------------------------

    field_phrases = _collect_field_phrases(
        document_analysis
    )

    # --------------------------------------------------------
    # STEP 2: IDENTIFY USER RESEARCH FOCUS
    # --------------------------------------------------------

    research_focus = _extract_research_focus(
        research_prompt
    )

    candidates = []

    # --------------------------------------------------------
    # STEP 3: PRIORITIZE THE USER'S RESEARCH REQUEST
    # --------------------------------------------------------

    if research_focus:

        prompt_candidates = (
            _build_prompt_candidates(
                research_focus,
                field_phrases,
            )
        )

        # The first query preserves the specific user
        # request rather than replacing it with the
        # document's general research topics.
        for phrase in prompt_candidates:

            _add_candidate(
                candidates,
                phrase,
            )

    # --------------------------------------------------------
    # STEP 4: ADD DOCUMENT MAIN TOPICS
    # --------------------------------------------------------

    for phrase in field_phrases.get(
        "main_topics",
        [],
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 5: ADD KEY FINDINGS
    # --------------------------------------------------------

    for phrase in field_phrases.get(
        "key_findings",
        [],
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 6: ADD IMPORTANT DATA
    # --------------------------------------------------------

    for phrase in field_phrases.get(
        "important_data",
        [],
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 7: ADD METHODOLOGY
    # --------------------------------------------------------

    for phrase in field_phrases.get(
        "methodology",
        [],
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 8: ADD OVERVIEW AS FALLBACK
    # --------------------------------------------------------

    for phrase in field_phrases.get(
        "overview",
        [],
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 9: DOCUMENT-BASED COMBINED QUERIES
    # --------------------------------------------------------

    for phrase in _build_combined_candidates(
        field_phrases
    ):

        _add_candidate(
            candidates,
            phrase,
        )

    # --------------------------------------------------------
    # STEP 10: RETURN REQUESTED NUMBER OF QUERIES
    # --------------------------------------------------------

    return candidates[:requested_limit]
