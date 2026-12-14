from backend.llm import embed_text


def get_embedding(text: str) -> list[float] | None:
    """Return an Ollama embedding, or None if unavailable."""
    return embed_text(text)


def cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:
    if len(first) != len(second) or not first:
        return 0.0

    dot = sum(a * b for a, b in zip(first, second))
    norm_a = sum(a * a for a in first) ** 0.5
    norm_b = sum(b * b for b in second) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)