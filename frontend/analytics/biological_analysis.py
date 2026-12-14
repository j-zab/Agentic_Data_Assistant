import pandas as pd


def validate_biological_dataset(
    frame: pd.DataFrame,
    required_columns: list[str],
) -> dict:
    missing = [
        column for column in required_columns
        if column not in frame.columns
    ]

    if missing:
        return {
            "valid": False,
            "missing_columns": missing,
            "message": (
                "Required columns are missing. "
                "Confirm the dataset's schema before analysis."
            ),
        }

    return {
        "valid": True,
        "missing_columns": [],
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "message": "Required columns are present.",
    }


def binary_outcome_summary(
    frame: pd.DataFrame,
    outcome_column: str,
) -> dict:
    """
    Summarise an explicitly identified binary outcome column.

    This function does not determine whether values are laboratory
    results, model predictions, or field observations.
    """
    if outcome_column not in frame.columns:
        raise ValueError(
            f"Column not found: {outcome_column}"
        )

    values = frame[outcome_column].dropna()

    counts = values.astype(str).value_counts()

    return {
        "outcome_column": outcome_column,
        "observations": int(len(values)),
        "categories": {
            str(key): int(value)
            for key, value in counts.items()
        },
        "note": (
            "Confirm the meaning and provenance of each category "
            "before interpreting it biologically."
        ),
    }


def missingness_report(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    total = len(frame)

    report = pd.DataFrame({
        "column": frame.columns,
        "missing_count": [
            int(frame[column].isna().sum())
            for column in frame.columns
        ],
    })

    report["missing_percent"] = (
        report["missing_count"] / total * 100
        if total
        else 0.0
    )

    return report.sort_values(
        "missing_percent",
        ascending=False,
    )