
import json
import re
from pathlib import Path

import pandas as pd

from backend.llm import chat_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = PROJECT_ROOT / "prompts" / "response_prompt.txt"

MAX_LLM_RECORDS = 50


def load_response_prompt() -> str:
    """Load the natural-language response prompt."""

    if not PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"Response prompt file not found: {PROMPT_PATH}"
        )

    return PROMPT_PATH.read_text(encoding="utf-8")


def dataframe_to_json(
    dataframe: pd.DataFrame,
    max_records: int = 50,
) -> str:
    """Convert query results into JSON for the language model."""

    if dataframe is None or dataframe.empty:
        return "[]"

    preview = dataframe.head(max_records).copy()

    preview = preview.astype(object).where(
        pd.notnull(preview),
        None,
    )

    records = preview.to_dict(orient="records")

    return json.dumps(
        records,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


def normalize_records(results):
    """
    Normalize database results into a list of dictionaries.

    Supports DataFrames, dictionaries, and iterable records.
    Also preserves SQL executor truncation metadata.
    """

    truncated = False
    max_rows = 0

    if results is None:
        return [], truncated, max_rows

    if isinstance(results, pd.DataFrame):

        truncated = results.attrs.get("truncated", False)
        max_rows = results.attrs.get("max_rows", 0)

        if results.empty:
            return [], truncated, max_rows

        cleaned = results.astype(object).where(
            pd.notnull(results),
            None,
        )

        records = cleaned.to_dict(orient="records")

        return records, truncated, max_rows

    if isinstance(results, dict):
        return [results], truncated, max_rows

    if hasattr(results, "to_dict"):
        try:
            records = results.to_dict(orient="records")
        except TypeError:
            records = [results.to_dict()]

        return records, truncated, max_rows

    records = list(results)

    return records, truncated, max_rows


def is_count_column(column_name: str) -> bool:
    """Identify columns that represent record counts."""

    normalized = re.sub(
        r"[^a-z0-9]+",
        " ",
        str(column_name).lower(),
    ).strip()

    count_names = {
        "count",
        "total",
        "total count",
        "total records",
        "record count",
        "number of records",
        "records count",
        "count records",
        "count of records",
    }

    return (
        normalized in count_names
        or normalized.startswith("count ")
        or normalized.endswith(" count")
    )


def format_value(value) -> str:
    """Format values for readable output."""

    if value is None:
        return "Not available"

    if isinstance(value, float) and value.is_integer():
        return f"{int(value):,}"

    if isinstance(value, int):
        return f"{value:,}"

    return str(value)


def format_simple_aggregation(
    question: str,
    records: list,
    truncated: bool = False,
) -> str | None:
    """
    Directly format simple grouped-count results.

    Returns None when the results do not match the expected
    structure, allowing Qwen3 to handle the question.
    """

    if not records or truncated:
        return None

    if not all(isinstance(record, dict) for record in records):
        return None

    columns = list(records[0].keys())

    if len(columns) != 2:
        return None

    count_columns = [
        column for column in columns
        if is_count_column(column)
    ]

    if len(count_columns) != 1:
        return None

    count_column = count_columns[0]

    group_columns = [
        column for column in columns
        if column != count_column
    ]

    if len(group_columns) != 1:
        return None

    group_column = group_columns[0]

    # Verify that every record has the expected columns
    # and that the count values are numeric.
    for record in records:

        if group_column not in record or count_column not in record:
            return None

        value = record[count_column]

        if value is not None:
            try:
                float(value)
            except (ValueError, TypeError):
                return None

    question_lower = question.lower()

    # Only apply direct formatting to questions that request
    # grouped totals, counts, or numbers of records.
    count_intent = any(
        phrase in question_lower
        for phrase in (
            "total number",
            "number of records",
            "record count",
            "total records",
            "count of records",
            "how many",
            "count each",
            "count by",
            "number in each",
        )
    )

    if not count_intent:
        return None

    lines = [
        "**Query Results Summary:**",
        "",
        f"The query returned **{len(records)} groups**.",
        "",
        f"| {group_column.replace('_', ' ').title()} | "
        f"{count_column} |",
        "|---|---:|",
    ]

    for record in records:

        group_value = record[group_column]
        count_value = record[count_column]

        group_display = (
            "Not specified"
            if group_value is None
            else str(group_value)
        )

        lines.append(
            f"| {group_display} | {format_value(count_value)} |"
        )

    lines.extend([
        "",
        "The figures represent the record counts returned "
        "for each group by the database.",
    ])

    return "\n".join(lines)


def generate_response(
    question: str,
    sql: str,
    results,
) -> str:
    """
    Convert database query results into a natural-language answer.

    Simple empty-result and grouped-count responses are handled
    directly in Python. Other questions are sent to Qwen3.
    """

    records, truncated, max_rows = normalize_records(results)

    print("\n========== RESPONSE GENERATOR DEBUG ==========")
    print("Question:", question)
    print("Results type:", type(results))
    print("Normalized records count:", len(records))
    print("Results preview:")
    print(
        json.dumps(
            records[:MAX_LLM_RECORDS],
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )
    print("Truncated:", truncated)
    print("Maximum rows:", max_rows)
    print("==============================================\n")

    # =========================================================
    # 1. HANDLE EMPTY RESULTS DIRECTLY
    # =========================================================

    if not records:

        print(
            "Reporting decision: Empty results. "
            "Returning Python-generated response."
        )

        return (
            "**Query Results Summary:**\n\n"
            "The query returned no matching records. "
            "This does not establish that the species, "
            "pathogen, or vector is absent from the area."
        )

    # =========================================================
    # 2. HANDLE SIMPLE GROUPED COUNTS DIRECTLY
    # =========================================================

    direct_answer = format_simple_aggregation(
        question=question,
        records=records,
        truncated=truncated,
    )

    if direct_answer is not None:

        print(
            "Reporting decision: Simple grouped aggregation. "
            "Returning Python-generated response without Qwen3."
        )

        return direct_answer

    # =========================================================
    # 3. PREPARE RESULTS FOR QWEN3
    # =========================================================

    displayed_records = records[:MAX_LLM_RECORDS]

    results_json = json.dumps(
        displayed_records,
        indent=2,
        ensure_ascii=False,
        default=str,
    )

    truncation_message = ""

    if truncated:

        truncation_message = (
            f"\nIMPORTANT: The database returned more than "
            f"{max_rows} rows. Only the first {max_rows} rows "
            "were retrieved by the application. Do not claim "
            "that the displayed rows represent the complete "
            "dataset or calculate dataset-wide totals from them."
        )

    elif len(records) > MAX_LLM_RECORDS:

        truncation_message = (
            f"\nIMPORTANT: {len(records)} result records were supplied, "
            f"but only the first {MAX_LLM_RECORDS} are included in "
            "the prompt. Do not treat this preview as the complete "
            "result set."
        )

    # =========================================================
    # 4. LOAD AND FORMAT REPORTING PROMPT
    # =========================================================

    template = load_response_prompt()

    try:

        prompt = template.format(
            question=question,
            sql=sql,
            results=results_json,
            truncation_message=truncation_message,
        )

    except KeyError as exc:

        raise RuntimeError(
            f"Unexpected placeholder in response_prompt.txt: {exc}"
        ) from exc

    # =========================================================
    # 5. SEND COMPLEX QUESTIONS TO QWEN3
    # =========================================================

    print(
        "Reporting decision: Complex or non-aggregation question. "
        "Sending results to Qwen3."
    )

    return chat_text(
        system_prompt=(
            "You are the SymbioVector scientific database reporting "
            "assistant. The supplied database results are authoritative. "
            "Inspect the records before answering. If one or more records "
            "are supplied, never claim that the query returned no matching "
            "records. Only describe results that are supported by the "
            "supplied data. Do not invent numbers, locations, species, "
            "pathogens, statistical findings, or scientific conclusions. "
            "Clearly distinguish database findings from scientific "
            "interpretation and recommendations."
        ),
        user_prompt=prompt,
        temperature=0.1,
    )
