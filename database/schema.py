import re
from functools import lru_cache

from sqlalchemy import text

from database.connection import get_engine
from config.settings import DB_SCHEMA


# ============================================================
# SQL SERVER IDENTIFIER FORMATTING
# ============================================================

def bracket_identifier(identifier: str) -> str:
    """
    Safely format a SQL Server identifier using square brackets.

    Example:
        Adult collections_Island survey_Updated_2026

    becomes:
        [Adult collections_Island survey_Updated_2026]
    """

    escaped_identifier = identifier.replace("]", "]]")
    return f"[{escaped_identifier}]"


# ============================================================
# COMPLETE DATABASE SCHEMA DISCOVERY
# ============================================================

@lru_cache(maxsize=16)
def get_database_schema(
    schema_name: str = DB_SCHEMA,
    max_tables: int | None = None,
) -> str:
    """
    Retrieve SQL Server table and view column metadata.

    By default, retrieves all tables and views visible in the
    specified schema.

    Set max_tables to a positive integer to impose a table limit.

    This function reads metadata only, not table contents.
    """

    if max_tables is not None and max_tables < 1:
        raise ValueError(
            "max_tables must be greater than or equal to 1, "
            "or None for all tables."
        )

    query = text(
        """
        SELECT
            TABLE_SCHEMA,
            TABLE_NAME,
            COLUMN_NAME,
            DATA_TYPE,
            CHARACTER_MAXIMUM_LENGTH,
            NUMERIC_PRECISION,
            NUMERIC_SCALE,
            IS_NULLABLE,
            ORDINAL_POSITION
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = :schema_name
        ORDER BY
            TABLE_NAME,
            ORDINAL_POSITION
        """
    )

    with get_engine().connect() as connection:
        rows = connection.execute(
            query,
            {"schema_name": schema_name},
        ).mappings().all()

    tables = {}

    for row in rows:

        table_name = row["TABLE_NAME"]

        # Apply a limit only when explicitly requested.
        if (
            table_name not in tables
            and max_tables is not None
            and len(tables) >= max_tables
        ):
            continue

        table_schema = row["TABLE_SCHEMA"]

        full_table_name = (
            f"{bracket_identifier(table_schema)}."
            f"{bracket_identifier(table_name)}"
        )

        tables.setdefault(full_table_name, [])

        datatype = row["DATA_TYPE"]
        datatype_lower = datatype.lower()

        max_length = row["CHARACTER_MAXIMUM_LENGTH"]
        precision = row["NUMERIC_PRECISION"]
        scale = row["NUMERIC_SCALE"]

        # ----------------------------------------------------
        # CHARACTER AND BINARY DATA TYPES
        # ----------------------------------------------------

        if (
            datatype_lower in {
                "varchar",
                "nvarchar",
                "char",
                "nchar",
                "varbinary",
                "binary",
            }
            and max_length is not None
        ):

            if max_length == -1:

                datatype = f"{datatype}(MAX)"

            else:

                # SQL Server reports byte lengths.
                # NVARCHAR and NCHAR use two bytes per character.
                if datatype_lower in {"nvarchar", "nchar"}:
                    max_length = max_length // 2

                datatype = f"{datatype}({max_length})"

        # ----------------------------------------------------
        # DECIMAL AND NUMERIC DATA TYPES
        # ----------------------------------------------------

        elif (
            datatype_lower in {"decimal", "numeric"}
            and precision is not None
        ):

            datatype = f"{datatype}({precision},{scale})"

        # ----------------------------------------------------
        # FLOAT PRECISION
        # ----------------------------------------------------

        elif (
            datatype_lower == "float"
            and precision is not None
        ):

            datatype = f"{datatype}({precision})"

        # ----------------------------------------------------
        # NULLABILITY
        # ----------------------------------------------------

        nullable = (
            "NULL"
            if row["IS_NULLABLE"] == "YES"
            else "NOT NULL"
        )

        # ----------------------------------------------------
        # EXACT COLUMN NAMES
        # ----------------------------------------------------

        column_name = bracket_identifier(
            row["COLUMN_NAME"]
        )

        column_description = (
            f"{column_name} ({datatype}, {nullable})"
        )

        tables[full_table_name].append(
            column_description
        )

    # --------------------------------------------------------
    # HANDLE EMPTY SCHEMAS
    # --------------------------------------------------------

    if not tables:
        return (
            f"No columns found in schema "
            f"{bracket_identifier(schema_name)}. "
            "Check DB_SCHEMA, the selected database, "
            "and database permissions."
        )

    # --------------------------------------------------------
    # BUILD SCHEMA TEXT
    # --------------------------------------------------------

    output = []

    for table_name, columns in tables.items():

        output.append(
            f"TABLE: {table_name}\n"
            + "\n".join(
                f"  - {column}"
                for column in columns
            )
        )

    return "\n\n".join(output)


# ============================================================
# TABLE NAME DISCOVERY
# ============================================================

def get_table_names(
    schema_name: str = DB_SCHEMA,
) -> list[str]:
    """
    Return all visible base table names in the specified schema.

    Names are returned without square brackets.
    """

    query = text(
        """
        SELECT TABLE_NAME
        FROM INFORMATION_SCHEMA.TABLES
        WHERE TABLE_SCHEMA = :schema_name
          AND TABLE_TYPE = 'BASE TABLE'
        ORDER BY TABLE_NAME
        """
    )

    with get_engine().connect() as connection:

        rows = connection.execute(
            query,
            {"schema_name": schema_name},
        ).scalars().all()

    return list(rows)


# ============================================================
# QUESTION TERM NORMALISATION
# ============================================================

STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "and",
    "or",
    "show",
    "give",
    "display",
    "list",
    "find",
    "tell",
    "me",
    "what",
    "which",
    "who",
    "how",
    "many",
    "much",
    "number",
    "total",
    "count",
    "all",
    "each",
    "every",
    "per",
    "their",
    "database",
    "data",
    "please",
    "can",
    "could",
    "would",
    "i",
    "want",
    "need",
    "record",
    "records",
}


# Map related words to common domain concepts.
#
# These mappings are only lexical aids for candidate table
# selection. They do not establish that two database columns
# have identical meanings.

TERM_SYNONYMS = {

    # --------------------------------------------------------
    # MOSQUITO AND VECTOR TERMINOLOGY
    # --------------------------------------------------------

    "mosquito": "mosquito",
    "mosquitoes": "mosquito",
    "anopheles": "mosquito",
    "anopheline": "mosquito",
    "anophelines": "mosquito",
    "gambiae": "mosquito",
    "funestus": "mosquito",
    "pharoensis": "mosquito",
    "coustani": "mosquito",
    "vector": "mosquito",
    "vectors": "mosquito",

    # --------------------------------------------------------
    # COLLECTION TERMINOLOGY
    # --------------------------------------------------------

    "collection": "collection",
    "collections": "collection",
    "collected": "collection",
    "collecting": "collection",
    "capture": "collection",
    "captures": "collection",
    "captured": "collection",
    "trapping": "collection",
    "trap": "collection",
    "traps": "collection",
    "trapped": "collection",

    # --------------------------------------------------------
    # SAMPLING AND SPECIMEN TERMINOLOGY
    # --------------------------------------------------------

    "sampling": "sample",
    "sample": "sample",
    "samples": "sample",
    "specimen": "specimen",
    "specimens": "specimen",
    "individual": "specimen",
    "individuals": "specimen",

    # --------------------------------------------------------
    # LOCATION TERMINOLOGY
    # --------------------------------------------------------

    "site": "site",
    "sites": "site",
    "location": "site",
    "locations": "site",
    "area": "site",
    "areas": "site",
    "village": "site",
    "villages": "site",
    "region": "region",
    "regions": "region",
    "county": "county",
    "counties": "county",
    "district": "district",
    "districts": "district",
    "island": "island",
    "islands": "island",

    # --------------------------------------------------------
    # HOUSEHOLD TERMINOLOGY
    # --------------------------------------------------------

    "households": "household",
    "household": "household",
    "homes": "household",
    "home": "household",

    # --------------------------------------------------------
    # LABORATORY AND INFECTION TERMINOLOGY
    # --------------------------------------------------------

    "screening": "screening",
    "screened": "screening",
    "testing": "screening",
    "tested": "screening",
    "test": "screening",
    "tests": "screening",
    "diagnosis": "screening",
    "diagnostic": "screening",
    "laboratory": "laboratory",
    "lab": "laboratory",
    "infection": "infection",
    "infected": "infection",
    "positive": "positive",
    "positives": "positive",
    "negative": "negative",
    "negatives": "negative",
    "pathogen": "pathogen",
    "pathogens": "pathogen",
    "microsporidia": "microsporidia",
    "microsporidium": "microsporidia",
    "mb": "microsporidia",

    # --------------------------------------------------------
    # DATE AND TIME TERMINOLOGY
    # --------------------------------------------------------

    "dates": "date",
    "date": "date",
    "dated": "date",
    "yearly": "year",
    "annual": "year",
    "annually": "year",
    "years": "year",
    "year": "year",
    "monthly": "month",
    "months": "month",
    "month": "month",
    "daily": "day",
    "days": "day",
    "day": "day",
    "period": "period",
    "periods": "period",
    "when": "date",
    "time": "date",
    "times": "date",

    # --------------------------------------------------------
    # SPECIES TERMINOLOGY
    # --------------------------------------------------------

    "species": "species",
    "specie": "species",

    # --------------------------------------------------------
    # ADULT AND LARVAL TERMINOLOGY
    # --------------------------------------------------------

    "adults": "adult",
    "adult": "adult",
    "larvae": "larva",
    "larva": "larva",
    "larval": "larva",
    "immature": "larva",

    # --------------------------------------------------------
    # COLLECTION METHOD TERMINOLOGY
    # --------------------------------------------------------

    "method": "method",
    "methods": "method",
    "technique": "method",
    "techniques": "method",
    "tool": "method",
    "tools": "method",
    "equipment": "method",
    "device": "method",
    "devices": "method",
}


def _normalise_schema_terms(
    value: str,
) -> set[str]:
    """
    Convert question and identifier text into comparable terms.

    Supports basic singular/plural normalisation and domain
    terminology mappings.

    This is a lightweight lexical matcher, not a semantic model.
    """

    words = re.findall(
        r"[a-z0-9]+",
        value.lower(),
    )

    normalised = set()

    for word in words:

        if word in STOP_WORDS:
            continue

        # Preserve words whose final s is part of the word.
        if word in {
            "species",
            "analysis",
            "status",
        }:
            singular = word

        elif len(word) > 4 and word.endswith("ies"):

            singular = word[:-3] + "y"

        elif (
            len(word) > 3
            and word.endswith("s")
            and not word.endswith("ss")
        ):

            singular = word[:-1]

        else:

            singular = word

        normalised.add(singular)

        # Apply domain synonym mapping.
        canonical = TERM_SYNONYMS.get(
            word,
            TERM_SYNONYMS.get(singular, singular),
        )

        normalised.add(canonical)

    return normalised


# ============================================================
# QUESTION INTENT DETECTION
# ============================================================

def _detect_question_intents(
    question: str,
) -> dict[str, bool]:
    """
    Detect broad domain and time-related intents.

    These indicators help rank candidate tables only.

    They must never be used to introduce unrequested SQL
    filters or grouping conditions.
    """

    question_lower = question.lower()

    return {

        "mosquito": bool(
            re.search(
                r"\bmosquito(?:es)?\b|\banopheles\b|"
                r"\bvector(?:s)?\b",
                question_lower,
            )
        ),

        "adult": bool(
            re.search(
                r"\badult(?:s)?\b",
                question_lower,
            )
        ),

        "larva": bool(
            re.search(
                r"\blarva(?:e|l)?\b|\bimmature\b",
                question_lower,
            )
        ),

        "collection": bool(
            re.search(
                r"\bcollect(?:ion|ions|ed|ing)?\b|"
                r"\bcaptur(?:e|es|ed|ing)\b|"
                r"\btrapp?(?:ing|ed|s)?\b",
                question_lower,
            )
        ),

        "specimen": bool(
            re.search(
                r"\bspecimen(?:s)?\b|\bindividual mosquitoes\b",
                question_lower,
            )
        ),

        "laboratory": bool(
            re.search(
                r"\blaboratory\b|\blab\b|\bscreen(?:ing|ed)?\b|"
                r"\btest(?:ing|ed|s)?\b|\bpcr\b",
                question_lower,
            )
        ),

        "microsporidia": bool(
            re.search(
                r"\bmicrosporidia\b|\bmicrosporidium\b|\bmb\b",
                question_lower,
            )
        ),

        "household": bool(
            re.search(
                r"\bhousehold(?:s)?\b|\bhome(?:s)?\b",
                question_lower,
            )
        ),

        "site": bool(
            re.search(
                r"\bstudy sites?\b|\bsite(?:s)?\b|"
                r"\blocations?\b|\bvillages?\b",
                question_lower,
            )
        ),

        "method": bool(
            re.search(
                r"\btrapping methods?\b|\bcollection methods?\b|"
                r"\bmethods?\b|\btraps?\b",
                question_lower,
            )
        ),

        # Only true when the user explicitly requests
        # a date/time-based analysis or filter.
        "date": bool(
            re.search(
                r"\bdate(?:s)?\b|\byear(?:s|ly)?\b|"
                r"\bannual(?:ly)?\b|\bmonth(?:s|ly)?\b|"
                r"\bdaily\b|\bday(?:s)?\b|\bwhen\b|"
                r"\bduring\b|\bbetween\b|\bfrom\s+\d{4}\b|"
                r"\bin\s+(?:19|20)\d{2}\b",
                question_lower,
            )
        ),
    }


# ============================================================
# SCHEMA BLOCK PARSING
# ============================================================

def _extract_table_name(
    table_line: str,
) -> str:
    """
    Extract the physical table name from a schema heading.

    Example:
        TABLE: [dbo].[Adult collections_Island survey_Updated_2026]

    Returns:
        Adult collections_Island survey_Updated_2026
    """

    identifiers = re.findall(
        r"\[([^\]]+)\]",
        table_line,
    )

    if identifiers:
        return identifiers[-1]

    return table_line.removeprefix(
        "TABLE: "
    ).strip()


def _extract_column_names(
    lines: list[str],
) -> list[str]:
    """
    Extract exact column names from formatted schema lines.

    Example:
        - [Study_site] (nvarchar, NULL)

    Returns:
        Study_site
    """

    column_names = []

    for line in lines:

        match = re.match(
            r"^\s*-\s*\[([^\]]+)\]\s+\(",
            line,
        )

        if match:

            column_names.append(
                match.group(1).strip()
            )

    return column_names


# ============================================================
# TABLE RELEVANCE SCORING
# ============================================================

def _score_table_relevance(
    question_terms: set[str],
    question_intents: dict[str, bool],
    table_name: str,
    column_names: list[str],
) -> dict:
    """
    Calculate a relevance score for one database table.

    Table-name matches receive more weight than column-name
    matches.

    Domain intent and column evidence provide additional
    relevance information.

    This function does not establish business semantics.
    """

    table_terms = _normalise_schema_terms(
        table_name
    )

    column_text = " ".join(
        column_names
    )

    column_terms = _normalise_schema_terms(
        column_text
    )

    table_overlap = (
        question_terms & table_terms
    )

    column_overlap = (
        question_terms & column_terms
    )

    # --------------------------------------------------------
    # BASE MATCHING SCORES
    # --------------------------------------------------------

    table_score = len(table_overlap) * 5

    column_score = len(column_overlap) * 2

    score = (
        table_score
        + column_score
    )

    # --------------------------------------------------------
    # COLUMN GROUPS
    # --------------------------------------------------------

    column_text_lower = " ".join(
        column_names
    ).lower()

    table_name_lower = table_name.lower()

    has_date_column = any(
        re.search(
            r"date|datetime|year|month|collected",
            column_name,
            re.I,
        )
        for column_name in column_names
    )

    has_collection_column = bool(
        re.search(
            r"collection|collect|capture|trap",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_larval_column = bool(
        re.search(
            r"larva|larval|immature",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_adult_column = bool(
        re.search(
            r"\badult\b|adult_",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_laboratory_column = bool(
        re.search(
            r"screen|test|pcr|laboratory|lab",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_microsporidia_column = bool(
        re.search(
            r"microsporidia|microsporidium|\bmb\b",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_household_column = bool(
        re.search(
            r"household",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_site_column = bool(
        re.search(
            r"study.?site|site|location|village",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    has_method_column = bool(
        re.search(
            r"method|trap|tool|technique",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    )

    # --------------------------------------------------------
    # DOMAIN INTENT MATCHING
    # --------------------------------------------------------

    # Collection questions should favour collection-related
    # tables, but not every mosquito table is a collection table.
    if (
        question_intents["collection"]
        and has_collection_column
    ):
        score += 5

    if (
        question_intents["adult"]
        and has_adult_column
    ):
        score += 5

    if (
        question_intents["larva"]
        and has_larval_column
    ):
        score += 5

    if (
        question_intents["specimen"]
        and re.search(
            r"specimen|sample|mosquito.?id",
            table_name_lower + " " + column_text_lower,
            re.I,
        )
    ):
        score += 4

    if (
        question_intents["laboratory"]
        and has_laboratory_column
    ):
        score += 5

    if (
        question_intents["microsporidia"]
        and has_microsporidia_column
    ):
        score += 7

    if (
        question_intents["household"]
        and has_household_column
    ):
        score += 5

    if (
        question_intents["site"]
        and has_site_column
    ):
        score += 4

    if (
        question_intents["method"]
        and has_method_column
    ):
        score += 4

    # --------------------------------------------------------
    # DATE RELEVANCE
    # --------------------------------------------------------

    # A date column contributes to ranking only when the
    # question explicitly contains a time/date requirement.
    #
    # A year embedded in a table name is not sufficient.
    if (
        question_intents["date"]
        and has_date_column
    ):
        score += 5

    # --------------------------------------------------------
    # RETURN SCORING DETAILS
    # --------------------------------------------------------

    return {
        "score": score,
        "table_matches": sorted(table_overlap),
        "column_matches": sorted(column_overlap),
        "has_date_column": has_date_column,
        "has_collection_column": has_collection_column,
        "has_larval_column": has_larval_column,
        "has_adult_column": has_adult_column,
        "has_laboratory_column": has_laboratory_column,
        "has_microsporidia_column": has_microsporidia_column,
        "has_household_column": has_household_column,
        "has_site_column": has_site_column,
        "has_method_column": has_method_column,
    }


# ============================================================
# QUESTION-SPECIFIC TABLE SELECTION
# ============================================================

def get_relevant_database_schema(
    question: str,
    max_tables: int = 12,
) -> str:
    """
    Rank database tables against a user's natural-language question.

    The full schema is retrieved first.

    Tables are ranked using:

        1. Table-name matches.
        2. Column-name matches.
        3. Domain terminology mappings.
        4. Adult/larval/laboratory intent.
        5. Collection, site, household, and method intent.
        6. Date relevance when explicitly requested.

    Complete table definitions are returned.

    Important:
        This ranking is heuristic. It does not establish table
        semantics, prove join relationships, or validate generated SQL.

        It does not add date filters to generated SQL.
    """

    if not question or not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    if max_tables < 1:
        raise ValueError(
            "max_tables must be at least 1."
        )

    question = question.strip()

    # --------------------------------------------------------
    # 1. Retrieve ALL table definitions.
    # --------------------------------------------------------

    full_schema = get_database_schema(
        max_tables=None
    )

    if (
        not full_schema.strip()
        or full_schema.startswith("No columns found")
    ):
        return full_schema

    # --------------------------------------------------------
    # 2. Split schema into individual table definitions.
    # --------------------------------------------------------

    blocks = re.split(
        r"(?m)(?=^TABLE: )",
        full_schema.strip(),
    )

    question_terms = _normalise_schema_terms(
        question
    )

    question_intents = _detect_question_intents(
        question
    )

    # --------------------------------------------------------
    # 3. Rank each table.
    # --------------------------------------------------------

    ranked = []

    for position, block in enumerate(blocks):

        if not block.startswith("TABLE: "):
            continue

        lines = block.splitlines()

        table_line = lines[0]

        # Extract exact physical table name.
        table_name = _extract_table_name(
            table_line
        )

        # Extract actual column names.
        column_names = _extract_column_names(
            lines[1:]
        )

        # Calculate relevance.
        relevance = _score_table_relevance(
            question_terms=question_terms,
            question_intents=question_intents,
            table_name=table_name,
            column_names=column_names,
        )

        ranked.append(
            {
                "score": relevance["score"],
                "position": position,
                "block": block,
                "table_name": table_name,
                "table_matches": relevance["table_matches"],
                "column_matches": relevance["column_matches"],
                "has_date_column": relevance["has_date_column"],
                "has_collection_column": relevance["has_collection_column"],
                "has_larval_column": relevance["has_larval_column"],
                "has_adult_column": relevance["has_adult_column"],
                "has_laboratory_column": relevance["has_laboratory_column"],
                "has_microsporidia_column": relevance["has_microsporidia_column"],
                "has_household_column": relevance["has_household_column"],
                "has_site_column": relevance["has_site_column"],
                "has_method_column": relevance["has_method_column"],
            }
        )

    # --------------------------------------------------------
    # 4. Handle missing table definitions.
    # --------------------------------------------------------

    if not ranked:
        return full_schema

    # --------------------------------------------------------
    # 5. Sort by relevance.
    #
    # Original database order is preserved when scores tie.
    # --------------------------------------------------------

    ranked.sort(
        key=lambda item: (
            -item["score"],
            item["position"],
        )
    )

    matching = [
        item
        for item in ranked
        if item["score"] > 0
    ]

    # --------------------------------------------------------
    # 6. Select relevant tables.
    # --------------------------------------------------------

    if matching:

        selected = matching[:max_tables]

        fallback_used = False

    else:

        # If lexical matching finds no candidates, return the
        # COMPLETE schema rather than silently selecting an
        # arbitrary subset of tables.
        #
        # This reduces the risk of excluding the correct table
        # before SQL generation begins.
        selected = ranked

        fallback_used = True

    # --------------------------------------------------------
    # 7. Print selection diagnostics.
    # --------------------------------------------------------

    print("\n========== SCHEMA TABLE SELECTION ==========")

    print(
        f"Question: {question}"
    )

    print(
        f"Total tables discovered: {len(ranked)}"
    )

    print(
        f"Tables selected: {len(selected)}"
    )

    print(
        f"Fallback used: {fallback_used}"
    )

    print(
        f"Detected question intents: {question_intents}"
    )

    for item in selected:

        print(
            f"\nTable: {item['table_name']}"
        )

        print(
            f"Relevance score: {item['score']}"
        )

        print(
            f"Table matches: {item['table_matches']}"
        )

        print(
            f"Column matches: {item['column_matches']}"
        )

        print(
            f"Date column available: {item['has_date_column']}"
        )

        print(
            f"Collection-related: {item['has_collection_column']}"
        )

        print(
            f"Adult-related: {item['has_adult_column']}"
        )

        print(
            f"Larval-related: {item['has_larval_column']}"
        )

        print(
            f"Laboratory-related: {item['has_laboratory_column']}"
        )

    print("============================================\n")

    # --------------------------------------------------------
    # 8. Return complete selected table definitions.
    # --------------------------------------------------------

    return "\n\n".join(
        item["block"]
        for item in selected
    )


# ============================================================
# SCHEMA CACHE REFRESH
# ============================================================

def refresh_database_schema(
    schema_name: str | None = None,
    max_tables: int | None = None,
) -> str:
    """
    Clear cached metadata and reread SQL Server schema information.

    By default, refreshes all tables in DB_SCHEMA.
    """

    get_database_schema.cache_clear()

    if schema_name is None:
        schema_name = DB_SCHEMA

    return get_database_schema(
        schema_name=schema_name,
        max_tables=max_tables,
    )
