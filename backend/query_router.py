import re


DATABASE_PATTERNS = [
    r"\b(database|table|records?|rows?)\b",
    r"\b(how many|count|number of|total|average|mean|median)\b",
    r"\b(collections?|surveillance|mosquitoes|larvae|traps?)\b",
    r"\b(species|pathogens?|positive|negative|prevalence)\b",
    r"\b(site|sites|county|counties|location|locations)\b",
    r"\b(monthly|weekly|yearly|trend|distribution|group by)\b",
    r"\b(from|in|within) (the )?(database|table|records)\b",
]

DOCUMENT_PATTERNS = [
    r"\b(uploaded|attached|document|paper|pdf|spreadsheet)\b",
    r"\b(this file|these files|the file|the paper)\b",
    r"\b(summarise|summarize|extract|according to|in the document)\b",
    r"\b(compare|comparison|cross-reference|cross reference)\b",
]


def route_query(
    question: str,
    has_uploaded_files: bool = False,
) -> str:
    """
    Return one of: database, document, combined, general.

    This is a transparent rule-based router. It can be replaced by
    a classifier later, but it must not bypass SQL validation.
    """
    question_lower = question.lower()

    database_intent = any(
        re.search(pattern, question_lower)
        for pattern in DATABASE_PATTERNS
    )

    document_intent = any(
        re.search(pattern, question_lower)
        for pattern in DOCUMENT_PATTERNS
    )

    compare_intent = bool(
        re.search(
            r"\b(compare|comparison|relate|relationship|against|versus|vs)\b",
            question_lower,
        )
    )

    if has_uploaded_files and database_intent and (
        document_intent or compare_intent
    ):
        return "combined"

    if database_intent:
        return "database"

    if has_uploaded_files and (
        document_intent or compare_intent
    ):
        return "document"

    if has_uploaded_files:
        return "document"

    return "general"