import pandas as pd
import plotly.express as px


def create_bar_chart(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str = "Bar chart",
    color_column: str | None = None,
):
    if x_column not in frame.columns:
        raise ValueError(f"Column not found: {x_column}")

    if y_column not in frame.columns:
        raise ValueError(f"Column not found: {y_column}")

    return px.bar(
        frame,
        x=x_column,
        y=y_column,
        color=color_column,
        title=title,
    )


def create_line_chart(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str = "Trend",
    color_column: str | None = None,
):
    if x_column not in frame.columns:
        raise ValueError(f"Column not found: {x_column}")

    if y_column not in frame.columns:
        raise ValueError(f"Column not found: {y_column}")

    return px.line(
        frame,
        x=x_column,
        y=y_column,
        color=color_column,
        markers=True,
        title=title,
    )


def create_scatter_chart(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str = "Scatter plot",
    color_column: str | None = None,
):
    if x_column not in frame.columns:
        raise ValueError(f"Column not found: {x_column}")

    if y_column not in frame.columns:
        raise ValueError(f"Column not found: {y_column}")

    return px.scatter(
        frame,
        x=x_column,
        y=y_column,
        color=color_column,
        title=title,
    )