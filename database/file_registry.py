import json
import logging
import uuid

from sqlalchemy import bindparam, text

from database.connection import get_engine


logger = logging.getLogger(__name__)


# ============================================================
# REGISTER UPLOADED FILE (EXISTING INTERFACE PRESERVED)
# ============================================================

def register_file(
    file_info: dict,
    processing: dict,
    conversation_id: str | None = None,
    category: str = "general",
    document_summary: dict | str | None = None,
) -> None:
    """
    Register an uploaded file, its extracted content,
    preview information, and AI-generated document summary.

    The conversation ID is optional but, when provided, must
    identify an existing sv_conversations record.

    The document summary is optional and is stored as JSON
    in the document_summary database column.
    """

    if isinstance(document_summary, dict):
        summary_value = json.dumps(
            document_summary,
            ensure_ascii=False,
            default=str,
        )

    elif isinstance(document_summary, str):
        summary_value = document_summary

    else:
        summary_value = None

    sql = text("""
        INSERT INTO dbo.sv_uploaded_files (
            file_id,
            conversation_id,
            original_name,
            extension,
            mime_type,
            storage_path,
            size_bytes,
            category,
            processing_status,
            extracted_text,
            preview_json,
            document_summary,
            uploaded_at
        )
        VALUES (
            :file_id,
            TRY_CONVERT(UNIQUEIDENTIFIER, :conversation_id),
            :original_name,
            :extension,
            :mime_type,
            :storage_path,
            :size_bytes,
            :category,
            :processing_status,
            :extracted_text,
            :preview_json,
            :document_summary,
            SYSUTCDATETIME()
        )
    """)

    with get_engine().begin() as connection:
        connection.execute(
            sql,
            {
                "file_id": file_info["file_id"],
                "conversation_id": conversation_id,
                "original_name": file_info["original_name"],
                "extension": file_info["extension"],
                "mime_type": file_info["mime_type"],
                "storage_path": file_info["storage_path"],
                "size_bytes": file_info["size_bytes"],
                "category": category,
                "processing_status": processing.get(
                    "status", "stored"
                ),
                "extracted_text": processing.get("text", ""),
                "preview_json": json.dumps(
                    processing.get("preview"),
                    ensure_ascii=False,
                    default=str,
                ) if processing.get("preview") is not None else None,
                "document_summary": summary_value,
            },
        )


# ============================================================
# LIST UPLOADED FILES (EXISTING INTERFACE PRESERVED)
# ============================================================

def list_files(conversation_id: str | None = None) -> list[dict]:
    """
    Retrieve uploaded files.

    When a conversation ID is supplied, only files belonging
    to that conversation are returned.

    IMPORTANT: A call without conversation_id returns a global
    listing. Restrict this API route to authorized administrators
    or require a conversation scope in multi-user deployments.
    """

    if conversation_id:
        sql = text("""
            SELECT
                CONVERT(NVARCHAR(36), file_id) AS file_id,
                original_name,
                extension,
                category,
                processing_status,
                size_bytes,
                uploaded_at
            FROM dbo.sv_uploaded_files
            WHERE conversation_id =
                TRY_CONVERT(UNIQUEIDENTIFIER, :conversation_id)
            ORDER BY uploaded_at DESC
        """)

        params = {"conversation_id": conversation_id}

    else:
        sql = text("""
            SELECT TOP (100)
                CONVERT(NVARCHAR(36), file_id) AS file_id,
                original_name,
                extension,
                category,
                processing_status,
                size_bytes,
                uploaded_at
            FROM dbo.sv_uploaded_files
            ORDER BY uploaded_at DESC
        """)

        params = {}

    with get_engine().connect() as connection:
        rows = connection.execute(
            sql,
            params,
        ).mappings().all()

    return [dict(row) for row in rows]


# ============================================================
# RETRIEVE UPLOADED DOCUMENTS FOR A CONVERSATION (NEW)
# ============================================================

def _parse_document_summary(value, file_id: str) -> dict | None:
    """Return a stored JSON object as a dict, or None if unusable."""
    if value is None or value == "":
        return None

    if isinstance(value, dict):
        return value

    if not isinstance(value, str):
        logger.warning(
            "Unsupported document summary type for file %s: %s",
            file_id,
            type(value).__name__,
        )
        return None

    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Invalid document_summary JSON for file %s", file_id)
        return None

    if not isinstance(parsed, dict):
        logger.warning("Document summary is not an object for file %s", file_id)
        return None

    return parsed


def get_files_by_ids(
    file_ids: list[str],
    conversation_id: str,
) -> list[dict]:
    """
    Retrieve stored document content only for the supplied conversation.

    Returns file metadata, extracted_text, and parsed document_summary.
    Unknown or unauthorized file IDs are not returned. Callers must
    verify that all requested IDs were returned when strict matching
    is required.

    Security: conversation_id is mandatory, and both identifiers are
    normalized as UUIDs before being passed to parameterized SQL.
    Possession of a conversation UUID is not user authorization; the
    calling API must authenticate and authorize the conversation.
    """
    if not conversation_id:
        raise ValueError("conversation_id is required for document retrieval.")

    try:
        safe_conversation_id = str(uuid.UUID(str(conversation_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid conversation_id UUID.") from exc

    if not isinstance(file_ids, (list, tuple)):
        raise ValueError("file_ids must be a list or tuple of UUIDs.")

    safe_ids = []
    seen = set()

    for value in file_ids:
        try:
            safe_id = str(uuid.UUID(str(value)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid file_id UUID: {value!r}") from exc
        if safe_id not in seen:
            seen.add(safe_id)
            safe_ids.append(safe_id)

    if not safe_ids:
        return []

    # SQLAlchemy expands the bound ID list safely into parameters.
    # SQL Server implicitly converts validated UUID strings for the
    # UNIQUEIDENTIFIER file_id column.
    sql = text("""
        SELECT
            CONVERT(NVARCHAR(36), file_id) AS file_id,
            CONVERT(NVARCHAR(36), conversation_id) AS conversation_id,
            original_name,
            extension,
            mime_type,
            category,
            processing_status,
            size_bytes,
            extracted_text,
            document_summary,
            uploaded_at
        FROM dbo.sv_uploaded_files
        WHERE conversation_id = TRY_CONVERT(UNIQUEIDENTIFIER, :conversation_id)
          AND file_id IN :file_ids
    """).bindparams(bindparam("file_ids", expanding=True))

    with get_engine().connect() as connection:
        rows = connection.execute(
            sql,
            {
                "conversation_id": safe_conversation_id,
                "file_ids": safe_ids,
            },
        ).mappings().all()

    records_by_id = {}
    for row in rows:
        record = dict(row)
        record["file_id"] = str(record["file_id"]).lower()
        record["document_summary"] = _parse_document_summary(
            record.get("document_summary"),
            record["file_id"],
        )
        record["extracted_text"] = record.get("extracted_text") or ""
        records_by_id[record["file_id"]] = record

    # Match requested order, independent of database row order.
    return [records_by_id[file_id] for file_id in safe_ids if file_id in records_by_id]


# ============================================================
# RETRIEVE A PERSISTED AI SUMMARY WITH CONVERSATION SCOPE
# ============================================================

def get_file_analysis(file_id: str, conversation_id: str) -> dict | None:
    """Retrieve only summary metadata (never full extracted text).

    The caller must additionally authorize access to conversation_id.
    Return None when the file is absent or outside the conversation.
    """
    try:
        safe_file_id = str(uuid.UUID(str(file_id)))
        safe_conversation_id = str(uuid.UUID(str(conversation_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("file_id and conversation_id must be UUIDs.") from exc

    statement = text("""
        SELECT CONVERT(NVARCHAR(36), file_id) AS file_id,
               original_name, processing_status, document_summary,
               uploaded_at
        FROM dbo.sv_uploaded_files
        WHERE file_id = TRY_CONVERT(UNIQUEIDENTIFIER, :file_id)
          AND conversation_id = TRY_CONVERT(UNIQUEIDENTIFIER, :conversation_id)
    """)
    with get_engine().connect() as connection:
        row = connection.execute(
            statement, {"file_id": safe_file_id,
                        "conversation_id": safe_conversation_id}
        ).mappings().first()
    if row is None:
        return None
    data = dict(row)
    summary = _parse_document_summary(data.get("document_summary"), safe_file_id)
    status = str(data.get("processing_status") or "").lower()

    if summary is not None:
        analysis_status = "generated"
    elif status in {"processing", "pending", "queued", "analyzing"}:
        analysis_status = "processing"
    elif status in {"analysis_failed", "failed", "error"}:
        analysis_status = "failed"
    elif status in {"processed", "stored", "previewed"}:
        analysis_status = "not_available"
    else:
        analysis_status = "not_applicable"

    return {
        "file_id": str(data["file_id"]),
        "original_name": data["original_name"],
        "processing_status": data["processing_status"],
        "document_summary_status": analysis_status,
        "document_summary": summary,
        "uploaded_at": data.get("uploaded_at"),
    }
