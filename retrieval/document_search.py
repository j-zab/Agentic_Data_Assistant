import json
import re
import uuid

from sqlalchemy import text

from database.connection import get_engine
from retrieval.chunking import chunk_text
from retrieval.embeddings import get_embedding, cosine_similarity


def index_document(file_id: str, extracted_text: str) -> int:
    """
    Split extracted text into chunks and save them to SQL Server.

    The embedding field is optional. An unavailable embedding model
    does not prevent indexing the document text.
    """
    chunks = chunk_text(extracted_text)

    with get_engine().begin() as connection:
        connection.execute(
            text("""
                DELETE FROM dbo.sv_document_chunks
                WHERE file_id = TRY_CONVERT(UNIQUEIDENTIFIER, :file_id)
            """),
            {"file_id": file_id},
        )

        for index, chunk in enumerate(chunks):
            vector = get_embedding(chunk)

            connection.execute(
                text("""
                    INSERT INTO dbo.sv_document_chunks (
                        file_id, chunk_index, chunk_text,
                        embedding_json, created_at
                    )
                    VALUES (
                        TRY_CONVERT(UNIQUEIDENTIFIER, :file_id),
                        :chunk_index,
                        :chunk_text,
                        :embedding_json,
                        SYSUTCDATETIME()
                    )
                """),
                {
                    "file_id": file_id,
                    "chunk_index": index,
                    "chunk_text": chunk,
                    "embedding_json": (
                        json.dumps(vector) if vector else None
                    ),
                },
            )

    return len(chunks)


def search_documents(
    query: str,
    file_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve relevant document passages.

    Uses cosine similarity when query and document embeddings are
    available. Otherwise, uses a simple lexical overlap score.
    """
    if not query.strip():
        return []

    query_embedding = get_embedding(query)

    sql = """
        SELECT
            CONVERT(NVARCHAR(36), c.file_id) AS file_id,
            f.original_name,
            c.chunk_index,
            c.chunk_text,
            c.embedding_json
        FROM dbo.sv_document_chunks AS c
        INNER JOIN dbo.sv_uploaded_files AS f
            ON f.file_id = c.file_id
    """

    params = {}

    if file_ids:
        valid_ids = []

        for value in file_ids:
            try:
                valid_ids.append(str(uuid.UUID(value)))
            except (ValueError, TypeError, AttributeError):
                continue

        if not valid_ids:
            return []

        placeholders = []

        for index, file_id in enumerate(valid_ids):
            key = f"file_id_{index}"
            placeholders.append(
                f"TRY_CONVERT(UNIQUEIDENTIFIER, :{key})"
            )
            params[key] = file_id

        sql += (
            " WHERE c.file_id IN ("
            + ", ".join(placeholders)
            + ")"
        )

    with get_engine().connect() as connection:
        rows = connection.execute(
            text(sql), params
        ).mappings().all()

    query_terms = set(
        re.findall(r"[a-z0-9]+", query.lower())
    )

    scored = []

    for row in rows:
        chunk = row["chunk_text"] or ""
        score = 0.0

        if query_embedding and row["embedding_json"]:
            try:
                stored = json.loads(row["embedding_json"])
                score = cosine_similarity(
                    query_embedding, stored
                )
            except (ValueError, TypeError):
                score = 0.0

        if score == 0.0:
            chunk_terms = set(
                re.findall(r"[a-z0-9]+", chunk.lower())
            )

            if query_terms:
                score = (
                    len(query_terms & chunk_terms)
                    / len(query_terms)
                )

        scored.append({
            "file_id": row["file_id"],
            "source": row["original_name"],
            "chunk_index": row["chunk_index"],
            "text": chunk,
            "score": float(score),
        })

    scored.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return scored[:max(1, top_k)]