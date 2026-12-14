
import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


# ============================================================
# REPORT CONFIGURATION
# ============================================================

SUPPORTED_FORMATS = {
    "xlsx": {
        "extension": ".xlsx",
        "content_type": (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
    },
    "csv": {
        "extension": ".csv",
        "content_type": "text/csv",
    },
    "pdf": {
        "extension": ".pdf",
        "content_type": "application/pdf",
    },
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_filename(question: str, extension: str) -> str:
    """Create a safe filename from the user's question."""

    filename = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        question.strip().lower(),
    )

    filename = filename.strip("_")[:60]

    if not filename:
        filename = "symbiovector_report"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return f"{filename}_{timestamp}{extension}"


def normalize_value(value: Any) -> Any:
    """Convert database values into export-friendly values."""

    if value is None:
        return ""

    if isinstance(value, (datetime,)):
        return value.isoformat()

    if hasattr(value, "item"):
        try:
            return normalize_value(value.item())
        except (ValueError, TypeError):
            pass

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)

    return value


def normalize_rows(rows: Any) -> list[dict]:
    """Normalize query results into a list of dictionaries."""

    if rows is None:
        return []

    if hasattr(rows, "to_dict"):
        try:
            rows = rows.to_dict(orient="records")
        except TypeError:
            rows = rows.to_dict()

    if isinstance(rows, dict):
        rows = [rows]

    normalized = []

    for row in rows:
        if isinstance(row, dict):
            normalized.append({
                str(key): normalize_value(value)
                for key, value in row.items()
            })

        else:
            normalized.append({
                "Value": normalize_value(row)
            })

    return normalized


def safe_cell_text(value: Any) -> str:
    """Convert a value to safe spreadsheet/CSV text."""

    value = normalize_value(value)

    if isinstance(value, str):
        # Prevent spreadsheet formula injection.
        if value.startswith(("=", "+", "-", "@")):
            return "'" + value

    return str(value)


# ============================================================
# EXCEL REPORT
# ============================================================

def generate_excel_report(
    question: str,
    answer: str,
    sql: str,
    rows: list[dict],
    generated_at: str,
) -> io.BytesIO:
    """
    Generate an Excel workbook containing:

    1. Report sheet: question, answer, SQL and timestamp.
    2. Query Results sheet: complete database results.
    """

    workbook = Workbook()

    # --------------------------------------------------------
    # REPORT SUMMARY SHEET
    # --------------------------------------------------------

    report_sheet = workbook.active
    report_sheet.title = "Report"

    report_sheet["A1"] = "SYMBIOVECTOR DATABASE REPORT"
    report_sheet["A1"].font = Font(
        bold=True,
        size=16,
        color="FFFFFF",
    )
    report_sheet["A1"].fill = PatternFill(
        "solid",
        fgColor="17365D",
    )
    report_sheet.merge_cells("A1:B1")

    metadata = [
        ("Report Generated", generated_at),
        ("User Question", question),
        ("Natural Language Analysis", answer),
        ("Total Records Returned", len(rows)),
        ("SQL Query", sql or "Not available"),
    ]

    current_row = 3

    for label, value in metadata:
        label_cell = report_sheet.cell(
            row=current_row,
            column=1,
            value=label,
        )

        label_cell.font = Font(bold=True, color="17365D")
        label_cell.fill = PatternFill(
            "solid",
            fgColor="D9EAF7",
        )
        label_cell.alignment = Alignment(
            vertical="top",
            wrap_text=True,
        )

        value_cell = report_sheet.cell(
            row=current_row,
            column=2,
            value=str(value or ""),
        )

        # Ensure text is not interpreted as an Excel formula.
        value_cell.data_type = "s"

        value_cell.alignment = Alignment(
            vertical="top",
            wrap_text=True,
        )

        current_row += 1

    report_sheet.column_dimensions["A"].width = 28
    report_sheet.column_dimensions["B"].width = 100

    for row_number in range(3, current_row):
        report_sheet.row_dimensions[row_number].height = 45

    # --------------------------------------------------------
    # QUERY RESULTS SHEET
    # --------------------------------------------------------

    results_sheet = workbook.create_sheet("Query Results")

    if rows:
        columns = list(rows[0].keys())

        for column_index, column_name in enumerate(
            columns,
            start=1,
        ):
            cell = results_sheet.cell(
                row=1,
                column=column_index,
                value=column_name,
            )

            cell.font = Font(
                bold=True,
                color="FFFFFF",
            )

            cell.fill = PatternFill(
                "solid",
                fgColor="17365D",
            )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )

        for row_index, record in enumerate(
            rows,
            start=2,
        ):
            for column_index, column_name in enumerate(
                columns,
                start=1,
            ):
                value = safe_cell_text(
                    record.get(column_name, "")
                )

                cell = results_sheet.cell(
                    row=row_index,
                    column=column_index,
                    value=value,
                )

                cell.alignment = Alignment(
                    vertical="top",
                    wrap_text=True,
                )

        results_sheet.freeze_panes = "A2"
        results_sheet.auto_filter.ref = (
            results_sheet.dimensions
        )

        for column_index, column_name in enumerate(
            columns,
            start=1,
        ):
            max_length = len(str(column_name))

            for record in rows[:200]:
                value = str(
                    record.get(column_name, "")
                )

                max_length = max(
                    max_length,
                    min(len(value), 40),
                )

            results_sheet.column_dimensions[
                get_column_letter(column_index)
            ].width = min(max(max_length + 3, 15), 40)

    else:
        results_sheet["A1"] = "No records returned."
        results_sheet["A1"].font = Font(italic=True)

    output = io.BytesIO()
    workbook.save(output)
    output.seek(0)

    return output


# ============================================================
# CSV REPORT
# ============================================================

def generate_csv_report(
    rows: list[dict],
) -> io.BytesIO:
    """
    Generate a CSV containing the complete database results.

    The CSV contains tabular data only, making it easy to
    import into Excel, Python, R, and other analysis tools.
    """

    output = io.StringIO(newline="")

    if rows:
        columns = list(rows[0].keys())

        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in rows:
            safe_record = {
                column: safe_cell_text(
                    record.get(column, "")
                )
                for column in columns
            }

            writer.writerow(safe_record)

    else:
        writer = csv.writer(output)
        writer.writerow(["Message"])
        writer.writerow(["No records returned."])

    # UTF-8 with BOM improves compatibility with Excel.
    encoded_output = io.BytesIO(
        output.getvalue().encode("utf-8-sig")
    )

    encoded_output.seek(0)

    return encoded_output


# ============================================================
# PDF REPORT
# ============================================================

def generate_pdf_report(
    question: str,
    answer: str,
    sql: str,
    rows: list[dict],
    generated_at: str,
) -> io.BytesIO:
    """
    Generate a PDF report with:

    1. Report title and generation date.
    2. User question.
    3. Qwen3 natural-language analysis.
    4. Number of records returned.
    5. Complete database results table.
    6. SQL query appendix.
    """

    output = io.BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="SymbioVector Database Report",
        author="SymbioVector AI Query",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=23,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=12,
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        alignment=TA_LEFT,
    )

    table_style = ParagraphStyle(
        "TableCell",
        parent=styles["BodyText"],
        fontSize=7,
        leading=9,
        wordWrap="CJK",
    )

    sql_style = ParagraphStyle(
        "SQLText",
        parent=styles["Code"],
        fontSize=7,
        leading=10,
        wordWrap="CJK",
    )

    story = []

    # --------------------------------------------------------
    # REPORT HEADER
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "SYMBIOVECTOR DATABASE REPORT",
            title_style,
        )
    )

    story.append(
        Paragraph(
            f"<b>Generated:</b> {generated_at}",
            body_style,
        )
    )

    story.append(
        Paragraph(
            f"<b>Total records returned:</b> {len(rows)}",
            body_style,
        )
    )

    story.append(Spacer(1, 10))

    # --------------------------------------------------------
    # USER QUESTION
    # --------------------------------------------------------

    story.append(
        Paragraph("User Question", heading_style)
    )

    story.append(
        Paragraph(
            str(question or "Not provided.").replace(
                "&", "&amp;"
            ).replace("<", "&lt;").replace(">", "&gt;"),
            body_style,
        )
    )

    # --------------------------------------------------------
    # QWEN3 NATURAL-LANGUAGE ANSWER
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Natural Language Analysis",
            heading_style,
        )
    )

    answer_text = str(
        answer or "No natural-language analysis available."
    )

    for paragraph in answer_text.splitlines():
        if paragraph.strip():
            escaped = (
                paragraph
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

            story.append(
                Paragraph(escaped, body_style)
            )

            story.append(Spacer(1, 4))

    # --------------------------------------------------------
    # QUERY RESULTS
    # --------------------------------------------------------

    story.append(
        Paragraph("Database Query Results", heading_style)
    )

    if rows:
        columns = list(rows[0].keys())

        table_data = [
            [
                Paragraph(
                    str(column).replace("&", "&amp;"),
                    table_style,
                )
                for column in columns
            ]
        ]

        for record in rows:
            table_data.append([
                Paragraph(
                    str(
                        safe_cell_text(
                            record.get(column, "")
                        )
                    ).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"),
                    table_style,
                )
                for column in columns
            ])

        available_width = (
            landscape(A4)[0] - 30 * mm
        )

        column_width = available_width / len(columns)

        results_table = Table(
            table_data,
            colWidths=[column_width] * len(columns),
            repeatRows=1,
        )

        results_table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#17365D"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.grey,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F2F6FA"),
                    ],
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    4,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    4,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    4,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    4,
                ),
            ])
        )

        story.append(results_table)

    else:
        story.append(
            Paragraph(
                "No records returned.",
                body_style,
            )
        )

    # --------------------------------------------------------
    # SQL APPENDIX
    # --------------------------------------------------------

    if sql:
        story.append(PageBreak())

        story.append(
            Paragraph(
                "SQL Query Used",
                heading_style,
            )
        )

        escaped_sql = (
            str(sql)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
            .replace(" ", "&nbsp;")
        )

        story.append(
            Paragraph(escaped_sql, sql_style)
        )

    # --------------------------------------------------------
    # PAGE NUMBER
    # --------------------------------------------------------

    def add_page_number(canvas, doc):
        canvas.saveState()

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)

        canvas.drawRightString(
            landscape(A4)[0] - 15 * mm,
            9 * mm,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    output.seek(0)

    return output


# ============================================================
# MAIN REPORT GENERATOR
# ============================================================

def generate_report(
    report_format: str,
    question: str,
    answer: str,
    sql: str,
    rows: Any,
) -> tuple[io.BytesIO, str, str]:
    """
    Generate a downloadable SymbioVector report.

    Parameters
    ----------
    report_format:
        xlsx, csv, or pdf.

    question:
        Original natural-language user question.

    answer:
        Natural-language answer generated by Qwen3.

    sql:
        SQL query executed against the database.

    rows:
        Complete database query results.

    Returns
    -------
    tuple:
        (file_buffer, filename, content_type)
    """

    report_format = (
        report_format.strip().lower().replace(".", "")
    )

    if report_format not in SUPPORTED_FORMATS:
        raise ValueError(
            "Unsupported report format. "
            "Choose xlsx, csv, or pdf."
        )

    if not question or not question.strip():
        raise ValueError(
            "A report question is required."
        )

    normalized_rows = normalize_rows(rows)

    generated_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    if report_format == "xlsx":
        file_buffer = generate_excel_report(
            question=question,
            answer=answer,
            sql=sql,
            rows=normalized_rows,
            generated_at=generated_at,
        )

    elif report_format == "csv":
        file_buffer = generate_csv_report(
            rows=normalized_rows,
        )

    else:
        file_buffer = generate_pdf_report(
            question=question,
            answer=answer,
            sql=sql,
            rows=normalized_rows,
            generated_at=generated_at,
        )

    config = SUPPORTED_FORMATS[report_format]

    filename = safe_filename(
        question,
        config["extension"],
    )

    return (
        file_buffer,
        filename,
        config["content_type"],
    )
