import pandas as pd


def describe_numeric(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
) -> dict:
    if frame.empty:
        return {
            "status": "empty",
            "message": "No data was supplied.",
        }

    numeric = frame.select_dtypes(include="number")

    if columns:
        missing = [
            column for column in columns
            if column not in numeric.columns
        ]

        if missing:
            raise ValueError(
                "These columns are not numeric or are missing: "
                + ", ".join(missing)
            )

        numeric = numeric[columns]

    if numeric.empty:
        return {
            "status": "no_numeric_columns",
            "message": "No numeric columns were available.",
        }

    return {
        "status": "ok",
        "row_count": len(frame),
        "summary": numeric.describe().to_dict(),
        "missing_values": numeric.isna().sum().to_dict(),
    }


def group_summary(
    frame: pd.DataFrame,
    group_column: str,
    value_column: str,
) -> pd.DataFrame:
    for column in (group_column, value_column):
        if column not in frame.columns:
            raise ValueError(f"Column not found: {column}")

    numeric = pd.to_numeric(
        frame[value_column],
        errors="coerce",
    )

    working = frame[[group_column]].copy()
    working[value_column] = numeric
    working = working.dropna(
        subset=[group_column, value_column]
    )

    return (
        working.groupby(group_column)[value_column]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
    )


def compare_groups_kruskal(
    frame: pd.DataFrame,
    group_column: str,
    value_column: str,
) -> dict:
    """
    Run a Kruskal-Wallis test for two or more independent groups.

    This test does not identify which specific groups differ and
    does not establish causality.
    """
    from scipy.stats import kruskal

    for column in (group_column, value_column):
        if column not in frame.columns:
            raise ValueError(f"Column not found: {column}")

    working = frame[[group_column, value_column]].copy()
    working[value_column] = pd.to_numeric(
        working[value_column],
        errors="coerce",
    )
    working = working.dropna()

    groups = []

    for _, subset in working.groupby(group_column):
        values = subset[value_column].to_numpy()

        if len(values) > 0:
            groups.append(values)

    if len(groups) < 2:
        raise ValueError(
            "At least two non-empty groups are required."
        )

    statistic, p_value = kruskal(*groups)

    return {
        "test": "Kruskal-Wallis",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "group_count": len(groups),
        "observations": int(len(working)),
        "interpretation": (
            "Evidence of a difference in group distributions at "
            "the chosen significance level."
            if p_value < 0.05
            else "Insufficient evidence of a difference at alpha=0.05."
        ),
        "causality_warning": (
            "This test does not establish a causal relationship."
        ),
    }