from pathlib import Path

from config.settings import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB


def validate_filename(filename: str) -> str:
    if not filename or not filename.strip():
        raise ValueError("A filename is required.")

    safe_name = Path(filename.replace("\\", "/")).name

    if safe_name in {"", ".", ".."}:
        raise ValueError("Invalid filename.")

    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"File type '{extension}' is not supported."
        )

    return safe_name


def validate_file_size(size_bytes: int) -> None:
    if size_bytes <= 0:
        raise ValueError("The uploaded file is empty.")

    maximum = MAX_UPLOAD_MB * 1024 * 1024

    if size_bytes > maximum:
        raise ValueError(
            f"File exceeds the {MAX_UPLOAD_MB} MB limit."
        )


def validate_category(category: str | None) -> str:
    category = (category or "general").strip().lower()

    allowed = {
        "general",
        "research_document",
        "surveillance_data",
        "biological_data",
        "image",
        "video",
    }

    if category not in allowed:
        raise ValueError(
            f"Unsupported category '{category}'. "
            f"Choose one of: {', '.join(sorted(allowed))}"
        )

    return category