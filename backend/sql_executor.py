
import re

import pandas as pd
import sqlparse
import sqlglot

from sqlglot import exp
from sqlalchemy import inspect, text

from database.connection import get_engine
from config.settings import MAX_ROWS, DB_SCHEMA


class SQLExecutionError(RuntimeError):
    """Raised when SQL validation or execution fails."""
    pass


FORBIDDEN_WORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "EXEC",
    "EXECUTE",
    "GRANT",
    "REVOKE",
    "DENY",
    "BACKUP",
    "RESTORE",
    "DBCC",
    "BULK",
    "OPENROWSET",
    "OPENDATASOURCE",
    "SHUTDOWN",
}


def validate_read_only_sql(sql: str) -> str:
    """
    Validate generated SQL before execution.

    Allows one SELECT query, including a read-only CTE query.
    This is defense in depth, not a replacement for read-only
    SQL Server database permissions.
    """

    if not sql or not sql.strip():
        raise SQLExecutionError("SQL query is empty.")

    candidate = sql.strip()

    # Reject SQL comments to prevent them from hiding content.
    # This is deliberately conservative: generated SQL must not
    # contain comments, including comments inside string literals.
    if (
        "--" in candidate
        or "/*" in candidate
        or "*/" in candidate
    ):
        raise SQLExecutionError(
            "SQL comments are not permitted in generated queries."
        )

    # Remove one optional final semicolon.
    if candidate.endswith(";"):
        candidate = candidate[:-1].rstrip()

    if not candidate:
        raise SQLExecutionError("SQL query is empty.")

    # Ensure the input contains exactly one statement.
    statements = [
        statement.strip()
        for statement in sqlparse.split(candidate)
        if statement.strip()
    ]

    if len(statements) != 1:
        raise SQLExecutionError(
            "Only one SQL statement is permitted."
        )

    # Parse using SQL Server syntax.
    try:
        parsed_statements = sqlglot.parse(
            candidate,
            read="tsql",
        )
    except Exception as exc:
        raise SQLExecutionError(
            f"Unable to parse SQL Server query: {exc}"
        ) from exc

    if (
        len(parsed_statements) != 1
        or parsed_statements[0] is None
    ):
        raise SQLExecutionError(
            "Only one valid SQL query is permitted."
        )

    parsed_query = parsed_statements[0]

    # Only SELECT queries and read-only CTE queries are permitted.
    if not isinstance(parsed_query, exp.Query):
        raise SQLExecutionError(
            "Only SELECT queries and read-only CTE queries are allowed."
        )

    # Remove SQL string literals before checking SQL keywords.
    # This prevents words inside ordinary string values from
    # being mistaken for SQL commands.
    scrubbed = re.sub(
        r"N?'(?:''|[^'])*'",
        "''",
        candidate,
        flags=re.IGNORECASE,
    )

    # Replace bracketed identifiers so a legitimate identifier
    # such as [Update] is not mistaken for a prohibited command.
    scrubbed = re.sub(
        r"\[(?:[^\]]|\]\])*\]",
        "[identifier]",
        scrubbed,
    )

    # Only SELECT or WITH may start the query.
    first_word = re.match(
        r"^\s*([A-Za-z]+)",
        scrubbed,
    )

    if not first_word:
        raise SQLExecutionError(
            "Unable to identify the SQL statement."
        )

    first = first_word.group(1).upper()

    if first not in {"SELECT", "WITH"}:
        raise SQLExecutionError(
            "Only SELECT queries and read-only CTE queries are allowed."
        )

    # Reject prohibited operations outside quoted strings
    # and bracketed identifiers.
    words = {
        word.upper()
        for word in re.findall(
            r"\b[A-Za-z_]+\b",
            scrubbed,
        )
    }

    forbidden = words.intersection(FORBIDDEN_WORDS)

    if forbidden:
        raise SQLExecutionError(
            "Forbidden SQL operation detected: "
            + ", ".join(sorted(forbidden))
        )

    # Block SELECT INTO and other INTO operations.
    if re.search(
        r"\bINTO\b",
        scrubbed,
        flags=re.IGNORECASE,
    ):
        raise SQLExecutionError(
            "INTO operations, including SELECT INTO, are not permitted."
        )

    # Block dynamic SQL execution, remote-query functions,
    # and operating-system command execution.
    if re.search(
        r"\b(?:sp_executesql|xp_cmdshell|OPENQUERY|OPENDATASOURCE|OPENROWSET)\b",
        scrubbed,
        flags=re.IGNORECASE,
    ):
        raise SQLExecutionError(
            "Dynamic SQL, system procedures, and remote-query "
            "operations are not permitted."
        )

    # A CTE must ultimately contain a SELECT statement.
    if first == "WITH" and not re.search(
        r"\bSELECT\b",
        scrubbed,
        flags=re.IGNORECASE,
    ):
        raise SQLExecutionError(
            "A CTE query must contain a SELECT statement."
        )

    # Reject data-modification or administrative nodes even when
    # the query begins with WITH or contains nested expressions.
    prohibited_nodes = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Merge,
        exp.Create,
        exp.Drop,
        exp.Alter,
        exp.Command,
    )

    for node in parsed_query.walk():
        if isinstance(node, prohibited_nodes):
            raise SQLExecutionError(
                "A prohibited SQL operation was detected."
            )

    return candidate


def validate_referenced_tables(sql: str, connection) -> None:
    """
    Validate referenced tables and views against SQL Server metadata.

    CTE names are excluded from physical-table validation.
    Unqualified table names are checked against DB_SCHEMA.
    """

    try:
        parsed_query = sqlglot.parse_one(
            sql,
            read="tsql",
        )
    except Exception as exc:
        raise SQLExecutionError(
            f"Unable to parse SQL for schema validation: {exc}"
        ) from exc

    # Identify common table expressions so they are not treated
    # as physical database tables.
    cte_names = {
        cte.alias_or_name.casefold()
        for cte in parsed_query.find_all(exp.CTE)
        if cte.alias_or_name
    }

    inspector = inspect(connection)
    metadata_cache = {}

    for table in parsed_query.find_all(exp.Table):
        table_name = table.name

        if not table_name:
            continue

        # Skip references to CTEs.
        if table_name.casefold() in cte_names:
            continue

        schema_name = table.db or DB_SCHEMA

        # Do not allow explicit cross-database references.
        if table.catalog:
            current_database = connection.engine.url.database

            if (
                not current_database
                or table.catalog.casefold()
                != current_database.casefold()
            ):
                raise SQLExecutionError(
                    "Cross-database references are not permitted: "
                    f"[{table.catalog}].[{schema_name}].[{table_name}]"
                )

        schema_key = schema_name.casefold()

        if schema_key not in metadata_cache:
            try:
                available_tables = inspector.get_table_names(
                    schema=schema_name
                )

                available_views = inspector.get_view_names(
                    schema=schema_name
                )

            except Exception as exc:
                raise SQLExecutionError(
                    f"Could not inspect SQL Server schema "
                    f"[{schema_name}]: {exc}"
                ) from exc

            metadata_cache[schema_key] = {
                name.casefold()
                for name in available_tables + available_views
            }

        if table_name.casefold() not in metadata_cache[schema_key]:
            raise SQLExecutionError(
                f"Unknown table or view: "
                f"[{schema_name}].[{table_name}]. "
                "The generated SQL references an object that "
                "does not exist in the configured schema."
            )


def execute_sql(sql: str) -> pd.DataFrame:
    """
    Execute one validated read-only SQL query.

    Referenced tables and views are checked against database metadata
    before execution.

    Returned rows are limited to MAX_ROWS. The DataFrame attrs
    preserve whether results were truncated and the configured limit.
    """

    safe_sql = validate_read_only_sql(sql)

    try:
        engine = get_engine()

        with engine.connect() as connection:
            # Validate table and view names before executing the query.
            validate_referenced_tables(
                safe_sql,
                connection,
            )

            result = connection.execute(text(safe_sql))

            columns = list(result.keys())

            # Fetch one extra row to determine whether the result
            # exceeds the configured application-level limit.
            rows = result.fetchmany(MAX_ROWS + 1)

        results_truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]

        dataframe = pd.DataFrame(
            rows,
            columns=columns,
        )

        dataframe.attrs["truncated"] = results_truncated
        dataframe.attrs["max_rows"] = MAX_ROWS

        return dataframe

    except SQLExecutionError:
        raise

    except Exception as exc:
        raise SQLExecutionError(
            f"Database query failed: {exc}"
        ) from exc
