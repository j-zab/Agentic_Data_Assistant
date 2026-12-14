from config.settings import (
    MAX_DOCUMENT_CHUNK_CHARS,
    DOCUMENT_CHUNK_OVERLAP,
)


def chunk_text(
    text: str,
    chunk_size: int = MAX_DOCUMENT_CHUNK_CHARS,
    overlap: int = DOCUMENT_CHUNK_OVERLAP,
) -> list[str]:
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    cleaned = "\n".join(
        line.rstrip()
        for line in text.replace("\x00", "").splitlines()
    ).strip()

    chunks = []
    start = 0

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))

        # Prefer ending at a paragraph or sentence boundary.
        if end < len(cleaned):
            boundary = max(
                cleaned.rfind("\n", start, end),
                cleaned.rfind(". ", start, end),
                cleaned.rfind(" ", start, end),
            )

            if boundary > start + chunk_size // 2:
                end = boundary + 1

        part = cleaned[start:end].strip()

        if part:
            chunks.append(part)

        if end >= len(cleaned):
            break

        start = max(end - overlap, start + 1)

    return chunks