
from pathlib import Path


def parse_document(file_path: str, extension: str) -> dict:
    extension = extension.lower()

    try:
        # =====================================================
        # PDF DOCUMENT EXTRACTION
        # =====================================================
        if extension == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(file_path)

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            if not text.strip():
                return {
                    "status": "ocr_required",
                    "text": "",
                    "message": (
                        "No selectable PDF text was found. "
                        "The document may be scanned and require OCR."
                    ),
                }

            return {
                "status": "processed",
                "text": text,
                "message": "PDF text extracted.",
            }

        # =====================================================
        # WORD DOCUMENT EXTRACTION
        # =====================================================
        if extension == ".docx":
            from docx import Document

            document = Document(file_path)

            paragraphs = [
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]

            # Include table contents as text.
            for table in document.tables:
                for row in table.rows:
                    paragraphs.append(
                        " | ".join(
                            cell.text for cell in row.cells
                        )
                    )

            return {
                "status": "processed",
                "text": "\n".join(paragraphs),
                "message": "Word document text extracted.",
            }

        # =====================================================
        # POWERPOINT PRESENTATION EXTRACTION
        # =====================================================
        if extension == ".pptx":
            from pptx import Presentation

            presentation = Presentation(file_path)

            slides_text = []

            for slide_number, slide in enumerate(
                presentation.slides,
                start=1
            ):
                slide_content = []

                for shape in slide.shapes:

                    # Extract text from text boxes and placeholders.
                    if shape.has_text_frame:
                        shape_text = shape.text.strip()

                        if shape_text:
                            slide_content.append(shape_text)

                    # Extract text from slide tables.
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = " | ".join(
                                cell.text.strip()
                                for cell in row.cells
                            )

                            if row_text.strip():
                                slide_content.append(row_text)

                if slide_content:
                    slides_text.append(
                        f"Slide {slide_number}\n"
                        + "\n".join(slide_content)
                    )

            extracted_text = "\n\n".join(slides_text)

            if not extracted_text.strip():
                return {
                    "status": "processing_failed",
                    "text": "",
                    "message": (
                        "No extractable text was found "
                        "in the PowerPoint presentation."
                    ),
                }

            return {
                "status": "processed",
                "text": extracted_text,
                "message": (
                    "PowerPoint slide text and tables extracted successfully."
                ),
            }

        # =====================================================
        # TEXT AND MARKDOWN DOCUMENT EXTRACTION
        # =====================================================
        if extension in {".txt", ".md"}:
            content = Path(file_path).read_text(
                encoding="utf-8",
                errors="replace",
            )

            return {
                "status": "processed",
                "text": content,
                "message": "Text file extracted.",
            }

        # =====================================================
        # UNSUPPORTED DOCUMENT TYPE
        # =====================================================
        return {
            "status": "not_applicable",
            "text": "",
            "message": (
                "This file type is handled by a different processor."
            ),
        }

    # =========================================================
    # MISSING DEPENDENCIES
    # =========================================================
    except ImportError as exc:
        return {
            "status": "dependency_missing",
            "text": "",
            "message": str(exc),
        }

    # =========================================================
    # OTHER PROCESSING ERRORS
    # =========================================================
    except Exception as exc:
        return {
            "status": "processing_failed",
            "text": "",
            "message": str(exc),
        }
