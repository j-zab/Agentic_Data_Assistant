from pathlib import Path

import pandas as pd


def preview_spreadsheet(
    file_path: str,
    extension: str,
    max_rows: int = 100,
) -> dict:
    extension = extension.lower()

    try:
        if extension == ".csv":
            frame = pd.read_csv(
                file_path,
                nrows=max_rows,
                encoding_errors="replace",
            )

        elif extension in {".xlsx", ".xls"}:
            frame = pd.read_excel(
                file_path,
                nrows=max_rows,
            )

        else:
            return {
                "status": "unsupported",
                "message": "Unsupported spreadsheet format.",
            }

        # JSON-compatible values for the preview.
        records = frame.astype(object).where(
            pd.notna(frame), None
        ).to_dict(orient="records")

        return {
            "status": "previewed",
            "filename": Path(file_path).name,
            "columns": [str(column) for column in frame.columns],
            "row_count_previewed": len(frame),
            "preview": records[:20],
            "text": frame.to_csv(index=False),
            "message": (
                f"Previewed up to {max_rows} rows. "
                "This is not a full import."
            ),
        }

    except ImportError as exc:
        return {
            "status": "dependency_missing",
            "message": str(exc),
        }

    except Exception as exc:
        return {
            "status": "processing_failed",
            "message": str(exc),
        }


def validate_import_frame(
    frame: pd.DataFrame,
    required_columns: list[str],
) -> None:
    """
    Validate required column names before a separately approved import.
    This function does not insert records into SQL Server.
    """
    if frame.empty:
        raise ValueError("The spreadsheet contains no data rows.")

    missing = [
        column for column in required_columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    if frame.columns.duplicated().any():
        raise ValueError(
            "The spreadsheet contains duplicate column names."
        )