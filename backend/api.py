
import json
import logging
import uuid
from typing import Optional
from starlette.concurrency import run_in_threadpool

from fastapi import (
    FastAPI,
    BackgroundTasks,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy import text

from backend.orchestrator import answer_message
from backend.sql_generator import (
    generate_sql,
    SQLGenerationError,
)
from backend.sql_executor import (
    execute_sql,
    SQLExecutionError,
)
from backend.response_generator import generate_response
from backend.document_analyzer import analyse_document

from backend.conversation_manager import (
    create_conversation,
    list_conversations,
    get_messages,
    add_message,
    conversation_exists,
    rename_conversation,
    clear_conversation,
    delete_conversation,
)

from database.connection import get_engine, test_connection
from database.file_registry import register_file, list_files, get_file_analysis

from ingestion.file_upload import save_uploaded_file
from ingestion.document_parser import parse_document
from ingestion.spreadsheet_importer import preview_spreadsheet
from ingestion.image_processor import process_image
from ingestion.video_processor import process_video
from ingestion.validation import validate_category

from retrieval.document_search import index_document

from config.settings import SYMBIOVECTOR_API_KEY as API_KEY


logger = logging.getLogger(__name__)

# Larger documents are processed after the upload response, so the UI
# can reconnect and fetch their saved analysis by file_id.
BACKGROUND_ANALYSIS_MIN_CHARACTERS = 12000


app = FastAPI(
    title="SymbioVector AI Query API",
    version="2.0.0",
    description=(
        "Local SymbioVector assistant for SQL Server queries, "
        "conversational research, documents, spreadsheets, "
        "images, videos, and biological data."
    ),
)


# ============================================================
# AUTHENTICATION
# ============================================================

def check_api_key(provided_key: Optional[str]) -> None:
    """
    Require an API key when one is configured in .env.

    If SYMBIOVECTOR_API_KEY is empty, authentication is disabled.
    """

    if API_KEY and provided_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key.",
        )


# ============================================================
# CHAT RESULT METADATA
# ============================================================

def build_message_metadata(result: dict) -> str:
    """Save SQL/document metadata and bounded academic/comparison previews.

    The full result is returned by /chat; a compact version is saved
    for reopening the conversation in Streamlit. Check that the SQL
    metadata_json column is large enough (prefer NVARCHAR(MAX)).
    """
    metadata = {
        "mode": result.get("mode"),
        "sql": result.get("sql"),
        "sources": result.get("sources", []),
    }

    if result.get("mode") in {"academic_research", "literature_comparison"}:
        publications = result.get("publications") or []
        if not isinstance(publications, list):
            publications = []

        metadata.update({
            "research_status": result.get("research_status"),
            "result_count": result.get("result_count", len(publications)),
            "research_queries": (result.get("research_queries") or [])[:20],
            "provider_status": result.get("provider_status") or {},
            "document_names": result.get("document_names") or [],
            "resolved_question": result.get("resolved_question"),
            "publications": [
                {
                    "title": item.get("title"),
                    "authors": item.get("authors", []),
                    "publication_year": item.get("publication_year"),
                    "journal": item.get("journal"),
                    "doi": item.get("doi"),
                    "url": item.get("url"),
                    "abstract": str(item.get("abstract") or "")[:600],
                }
                for item in publications[:20]
                if isinstance(item, dict)
            ],
            "publications_truncated_in_history": len(publications) > 20,
        })

        if result.get("mode") == "literature_comparison":
            comparison = result.get("literature_comparison") or {}
            if not isinstance(comparison, dict):
                comparison = {}
            rows = comparison.get("comparisons") or []
            if not isinstance(rows, list):
                rows = []
            metadata["literature_comparison"] = {
                "status": comparison.get("status", "unknown"),
                "summary": str(comparison.get("summary") or "")[:1600],
                "compared_count": comparison.get("compared_count", 0),
                "potential_gaps": (comparison.get("potential_gaps") or [])[:5],
                "limitations": (comparison.get("limitations") or [])[:8],
                "comparisons": [
                    {
                        "publication_index": item.get("publication_index"),
                        "title": item.get("title"),
                        "url": item.get("url"),
                        "doi": item.get("doi"),
                        "relation": item.get("relation"),
                        "document_evidence": item.get("document_evidence"),
                        "publication_evidence": item.get("publication_evidence"),
                        "methods_comparison": item.get("methods_comparison"),
                        "findings_comparison": item.get("findings_comparison"),
                        "potential_gap": item.get("potential_gap"),
                        "limitations": item.get("limitations"),
                    }
                    for item in rows[:6] if isinstance(item, dict)
                ],
            }

    return json.dumps(metadata, ensure_ascii=False, default=str)


# ============================================================
# REQUEST MODELS
# ============================================================

class QueryRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
    )


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=4000,
    )
    conversation_id: Optional[str] = None
    file_ids: list[str] = Field(default_factory=list)


class CreateConversationRequest(BaseModel):
    title: str = Field(
        default="New conversation",
        min_length=1,
        max_length=300,
    )


class RenameConversationRequest(BaseModel):
    title: str = Field(
        min_length=1,
        max_length=300,
    )


class EditMessageRequest(BaseModel):
    content: str = Field(
        min_length=1,
        max_length=4000,
    )
    file_ids: list[str] = Field(default_factory=list)


# ============================================================
# HELPER: VALIDATE FILES BELONG TO A CONVERSATION
# ============================================================

def get_safe_file_ids(
    conversation_id: str,
    file_ids: list[str],
) -> list[str]:
    """
    Return only valid uploaded-file IDs associated with this
    conversation.
    """

    try:
        parsed_conversation_id = str(
            uuid.UUID(conversation_id)
        )
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID.",
        ) from exc

    safe_file_ids = []

    if not file_ids:
        return safe_file_ids

    with get_engine().connect() as connection:
        for file_id in file_ids:
            try:
                parsed_file_id = str(uuid.UUID(file_id))
            except (ValueError, TypeError, AttributeError):
                continue

            found = connection.execute(
                text("""
                    SELECT COUNT(*)
                    FROM dbo.sv_uploaded_files
                    WHERE file_id =
                        TRY_CONVERT(
                            UNIQUEIDENTIFIER,
                            :file_id
                        )
                      AND conversation_id =
                        TRY_CONVERT(
                            UNIQUEIDENTIFIER,
                            :conversation_id
                        )
                """),
                {
                    "file_id": parsed_file_id,
                    "conversation_id": parsed_conversation_id,
                },
            ).scalar_one()

            if found:
                safe_file_ids.append(parsed_file_id)

    return safe_file_ids


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    """
    Check API availability and SQL Server connectivity.
    """

    try:
        database_info = test_connection()

        return {
            "status": "ok",
            "service": "SymbioVector AI Query API",
            "database": database_info,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {exc}",
        ) from exc


# ============================================================
# LIGHTWEIGHT LIVENESS CHECK (NO DATABASE OR OLLAMA CALL)
# ============================================================

@app.get("/health/live")
async def health_live():
    """Confirm that the FastAPI event loop can respond."""
    return {
        "status": "ok",
        "service": "SymbioVector AI Query API",
        "database_checked": False,
    }


# ============================================================
# ORIGINAL NATURAL-LANGUAGE SQL ENDPOINT
# ============================================================

@app.post("/ask")
def ask_question(
    request: QueryRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Preserve the original endpoint for natural-language SQL queries.
    """

    check_api_key(x_api_key)

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    try:
        # 1. Generate SQL.
        sql = generate_sql(question)

        # 2. Execute the validated SQL.
        dataframe = execute_sql(sql)

        # 3. Generate a natural-language answer.
        answer = generate_response(
            question=question,
            sql=sql,
            results=dataframe,
        )

        return {
            "question": question,
            "sql": sql,
            "answer": answer,
            "rows": dataframe.to_dict(orient="records"),
            "truncated": dataframe.attrs.get(
                "truncated",
                False,
            ),
            "max_rows": dataframe.attrs.get(
                "max_rows",
                0,
            ),
        }

    except SQLGenerationError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except SQLExecutionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Query request failed: {exc}",
        ) from exc


# ============================================================
# CREATE CONVERSATION
# ============================================================

@app.post("/conversations")
def new_conversation(
    request: CreateConversationRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    check_api_key(x_api_key)

    try:
        title = request.title.strip() or "New conversation"

        conversation_id = create_conversation(title)

        return {
            "conversation_id": conversation_id,
            "title": title,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not create conversation: {exc}",
        ) from exc


# ============================================================
# LIST CONVERSATIONS
# ============================================================

@app.get("/conversations")
def conversations(
    x_api_key: Optional[str] = Header(default=None),
):
    check_api_key(x_api_key)

    try:
        return {
            "conversations": list_conversations(),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not list conversations: {exc}",
        ) from exc


# ============================================================
# RENAME CONVERSATION
# ============================================================

@app.patch("/conversations/{conversation_id}")
def rename_conversation_endpoint(
    conversation_id: str,
    request: RenameConversationRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    """Rename an existing conversation."""

    check_api_key(x_api_key)

    title = request.title.strip()

    if not title:
        raise HTTPException(
            status_code=400,
            detail="Conversation title cannot be empty.",
        )

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        rename_conversation(
            conversation_id,
            title,
        )

        return {
            "conversation_id": conversation_id,
            "title": title,
            "message": "Conversation renamed successfully.",
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not rename conversation: {exc}",
        ) from exc


# ============================================================
# CLEAR CONVERSATION MESSAGES
# ============================================================

@app.delete("/conversations/{conversation_id}/messages")
def clear_conversation_endpoint(
    conversation_id: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Clear chat messages while preserving the conversation record
    and uploaded files.
    """

    check_api_key(x_api_key)

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        clear_conversation(conversation_id)

        return {
            "conversation_id": conversation_id,
            "message": "Conversation messages cleared.",
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not clear conversation: {exc}",
        ) from exc


# ============================================================
# DELETE CONVERSATION
# ============================================================

@app.delete("/conversations/{conversation_id}")
def delete_conversation_endpoint(
    conversation_id: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Delete a conversation and its messages.

    Uploaded files are not explicitly deleted by this endpoint.
    """

    check_api_key(x_api_key)

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        delete_conversation(conversation_id)

        return {
            "conversation_id": conversation_id,
            "message": "Conversation deleted successfully.",
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not delete conversation. Check for related "
                f"database records or foreign-key constraints: {exc}"
            ),
        ) from exc


# ============================================================
# GET CONVERSATION HISTORY AND ASSOCIATED FILES
# ============================================================

@app.get("/conversations/{conversation_id}")
def conversation_detail(
    conversation_id: str,
    x_api_key: Optional[str] = Header(default=None),
):
    check_api_key(x_api_key)

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    try:
        return {
            "conversation_id": conversation_id,
            "messages": get_messages(conversation_id),
            "files": list_files(conversation_id),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve conversation: {exc}",
        ) from exc


# ============================================================
# RETRIEVE A SAVED DOCUMENT SUMMARY (NO OLLAMA RE-RUN)
# ============================================================

@app.get("/conversations/{conversation_id}/files/{file_id}/analysis")
def conversation_file_analysis(
    conversation_id: str,
    file_id: str,
    x_api_key: Optional[str] = Header(default=None),
):
    """Read a completed upload summary for one scoped conversation."""
    check_api_key(x_api_key)
    try:
        safe_conversation_id = str(uuid.UUID(str(conversation_id)))
        safe_file_id = str(uuid.UUID(str(file_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid UUID.") from exc

    if not conversation_exists(safe_conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    try:
        analysis = get_file_analysis(safe_file_id, safe_conversation_id)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not retrieve document analysis: {exc}"
        ) from exc
    if analysis is None:
        raise HTTPException(status_code=404, detail="Document not found in conversation.")
    return analysis


# ============================================================
# EDIT A QUESTION AND REGENERATE ITS ANSWER
# ============================================================

@app.post(
    "/conversations/{conversation_id}/messages/{message_id}/edit"
)
def edit_message_and_regenerate(
    conversation_id: str,
    message_id: int,
    request: EditMessageRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Edit a saved user question and regenerate its answer.

    Later messages are removed because they may depend on the
    edited question. The new answer is generated before the
    saved history is changed.
    """

    check_api_key(x_api_key)

    edited_question = request.content.strip()

    if not edited_question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if not conversation_exists(conversation_id):
        raise HTTPException(
            status_code=404,
            detail="Conversation not found.",
        )

    parsed_conversation_id = str(uuid.UUID(conversation_id))

    try:
        # Confirm the target is a user message in this conversation
        # and retrieve the preceding history.
        with get_engine().connect() as connection:
            target = connection.execute(
                text("""
                    SELECT message_id, role, content
                    FROM dbo.sv_conversation_messages
                    WHERE message_id = :message_id
                      AND conversation_id =
                          TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                """),
                {
                    "message_id": message_id,
                    "id": parsed_conversation_id,
                },
            ).mappings().first()

            if target is None:
                raise HTTPException(
                    status_code=404,
                    detail="Message not found in this conversation.",
                )

            if target["role"] != "user":
                raise HTTPException(
                    status_code=400,
                    detail="Only user messages can be edited.",
                )

            previous_rows = connection.execute(
                text("""
                    SELECT *
                    FROM (
                        SELECT TOP (20)
                            message_id,
                            role,
                            content,
                            metadata_json,
                            created_at
                        FROM dbo.sv_conversation_messages
                        WHERE conversation_id =
                            TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                          AND message_id < :message_id
                        ORDER BY message_id DESC
                    ) AS previous_messages
                    ORDER BY message_id ASC
                """),
                {
                    "id": parsed_conversation_id,
                    "message_id": message_id,
                },
            ).mappings().all()

        history = [
            {
                "message_id": row["message_id"],
                "role": row["role"],
                "content": row["content"],
                "metadata_json": row["metadata_json"],
                "created_at": row["created_at"],
            }
            for row in previous_rows
        ]

        safe_file_ids = get_safe_file_ids(
            parsed_conversation_id,
            request.file_ids,
        )

        # Generate the new answer before modifying saved messages.
        result = answer_message(
            question=edited_question,
            history=history,
            file_ids=safe_file_ids,
            conversation_id=parsed_conversation_id,
        )

        if not isinstance(result, dict) or "answer" not in result:
            raise RuntimeError(
                "The assistant did not return an answer."
            )

        metadata_json = build_message_metadata(result)

        # Atomically update the question, remove all later messages,
        # and save the regenerated answer.
        with get_engine().begin() as connection:
            current_target = connection.execute(
                text("""
                    SELECT role
                    FROM dbo.sv_conversation_messages
                    WHERE message_id = :message_id
                      AND conversation_id =
                          TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                """),
                {
                    "message_id": message_id,
                    "id": parsed_conversation_id,
                },
            ).mappings().first()

            if current_target is None or current_target["role"] != "user":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The question changed or was removed while "
                        "regeneration was in progress. Reload the chat."
                    ),
                )

            connection.execute(
                text("""
                    UPDATE dbo.sv_conversation_messages
                    SET content = :content,
                        metadata_json = N'{}'
                    WHERE message_id = :message_id
                      AND conversation_id =
                          TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                """),
                {
                    "content": edited_question,
                    "message_id": message_id,
                    "id": parsed_conversation_id,
                },
            )

            connection.execute(
                text("""
                    DELETE FROM dbo.sv_conversation_messages
                    WHERE conversation_id =
                        TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                      AND message_id > :message_id
                """),
                {
                    "id": parsed_conversation_id,
                    "message_id": message_id,
                },
            )

            connection.execute(
                text("""
                    INSERT INTO dbo.sv_conversation_messages (
                        conversation_id,
                        role,
                        content,
                        metadata_json,
                        created_at
                    )
                    VALUES (
                        TRY_CONVERT(UNIQUEIDENTIFIER, :id),
                        N'assistant',
                        :content,
                        :metadata,
                        SYSUTCDATETIME()
                    )
                """),
                {
                    "id": parsed_conversation_id,
                    "content": result["answer"],
                    "metadata": metadata_json,
                },
            )

            connection.execute(
                text("""
                    UPDATE dbo.sv_conversations
                    SET updated_at = SYSUTCDATETIME()
                    WHERE conversation_id =
                        TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                """),
                {"id": parsed_conversation_id},
            )

        return {
            **result,
            "conversation_id": parsed_conversation_id,
            "message_id": message_id,
            "message": "Question updated and answer regenerated.",
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not edit and regenerate message: {exc}",
        ) from exc


# ============================================================
# PERSISTED DOCUMENT ANALYSIS AND INDEXING
# ============================================================

def update_registered_file(
    file_id: str,
    *,
    processing_status: str,
    document_summary: dict | str | None = None,
) -> None:
    """Update one existing file after analysis without inserting a duplicate.

    Only backend-generated file IDs reach this helper. Parameterized SQL is
    used even though the ID has already been generated by the upload layer.
    """
    safe_file_id = str(uuid.UUID(str(file_id)))
    if isinstance(document_summary, (dict, list)):
        summary_value = json.dumps(document_summary, ensure_ascii=False, default=str)
    elif isinstance(document_summary, str):
        summary_value = document_summary
    else:
        summary_value = None

    with get_engine().begin() as connection:
        result = connection.execute(
            text("""
                UPDATE dbo.sv_uploaded_files
                SET processing_status = :processing_status,
                    document_summary = :document_summary
                WHERE file_id = TRY_CONVERT(UNIQUEIDENTIFIER, :file_id)
            """),
            {
                "file_id": safe_file_id,
                "processing_status": processing_status,
                "document_summary": summary_value,
            },
        )
        if result.rowcount == 0:
            raise RuntimeError("Registered file not found during analysis update.")


def finalize_registered_document(
    file_id: str,
    original_name: str,
    extracted_text: str,
) -> dict:
    """Analyze and index a previously registered document.

    The summary is persisted BEFORE indexing, so a recoverable indexing
    failure cannot discard a successful AI analysis. This function is also
    callable by the synchronous upload path to preserve old behavior.
    """
    summary = None
    summary_status = "not_applicable"
    summary_error = None
    chunk_count = 0
    indexing_error = None

    if extracted_text.strip():
        try:
            summary = analyse_document(
                extracted_text=extracted_text,
                original_name=original_name,
            )
            if summary is None or summary == "":
                raise RuntimeError("The document analyzer returned an empty summary.")
            summary_status = "generated"
        except Exception as exc:
            summary_status = "failed"
            summary_error = str(exc)
            logger.exception("Document AI analysis failed for %s", original_name)

    # Store an error marker only when there is no generated summary.
    # The existing file_registry.get_file_analysis treats a JSON object as
    # an available summary; a failed analysis must not look like success.
    stored_summary = summary if summary_status == "generated" else None
    try:
        update_registered_file(
            file_id,
            processing_status="processed" if summary_status == "generated" else "analysis_failed",
            document_summary=stored_summary,
        )
    except Exception:
        logger.exception("Could not persist analysis result for file %s", file_id)
        raise

    if extracted_text.strip():
        try:
            chunk_count = index_document(file_id, extracted_text)
        except Exception as exc:
            indexing_error = str(exc)
            logger.exception("Document indexing failed for file %s", file_id)
            # Preserve generated summary; report indexing errors separately.

    return {
        "document_summary": summary,
        "document_summary_status": summary_status,
        "document_summary_error": summary_error,
        "chunks_indexed": chunk_count,
        "indexing_error": indexing_error,
    }


def run_background_document_analysis(
    file_id: str,
    original_name: str,
    extracted_text: str,
) -> None:
    """Best-effort local background processing for long documents.

    FastAPI BackgroundTasks are IN-PROCESS, not a durable job queue.
    If Uvicorn reloads or stops, an unfinished task can be interrupted.
    The database row will remain marked 'processing', allowing a later
    recovery or retry implementation to find it.
    """
    try:
        finalize_registered_document(file_id, original_name, extracted_text)
    except Exception:
        logger.exception("Background processing terminated for %s", file_id)
        try:
            update_registered_file(file_id, processing_status="analysis_failed")
        except Exception:
            logger.exception("Unable to mark background failure for %s", file_id)


# ============================================================
# UPLOAD AND PROCESS FILES (EXISTING ENDPOINT PRESERVED)
# ============================================================

@app.post("/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conversation_id: Optional[str] = Form(default=None),
    category: str = Form(default="general"),
    background_processing: Optional[bool] = Form(default=None),
    x_api_key: Optional[str] = Header(default=None),
):
    """Upload a file, register it early, then analyze documents.

    Small documents remain synchronous, preserving the current Streamlit UI.
    Documents with at least 12,000 extracted characters are automatically
    scheduled for best-effort background processing unless explicitly
    overridden by the optional form field 'background_processing'.
    The frontend can recover completed results using the existing scoped
    GET /conversations/{conversation_id}/files/{file_id}/analysis endpoint.
    """
    check_api_key(x_api_key)

    if conversation_id and not await run_in_threadpool(
        conversation_exists, conversation_id
    ):
        raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        category = validate_category(category)
        file_info = await save_uploaded_file(file)
        extension = file_info["extension"].lower()
        file_path = file_info["storage_path"]

        document_extensions = {".pdf", ".docx", ".txt", ".md", ".pptx"}
        if extension in document_extensions:
            processing = await run_in_threadpool(
                parse_document, file_path, extension
            )
        elif extension in {".csv", ".xlsx", ".xls"}:
            processing = await run_in_threadpool(
                preview_spreadsheet, file_path, extension
            )
        elif extension in {".png", ".jpg", ".jpeg", ".webp"}:
            processing = await run_in_threadpool(process_image, file_path)
        elif extension in {".mp4", ".avi", ".mov", ".mkv"}:
            processing = await run_in_threadpool(process_video, file_path)
        else:
            processing = {
                "status": "stored", "text": "",
                "message": "File stored, but no processor is configured for this file type.",
            }

        extracted_text = processing.get("text") or ""
        should_analyze = (
            extension in document_extensions
            and processing.get("status") == "processed"
            and bool(extracted_text.strip())
        )
        run_background = (
            should_analyze
            and (
                len(extracted_text) >= BACKGROUND_ANALYSIS_MIN_CHARACTERS
                if background_processing is None
                else background_processing
            )
        )

        logger.info(
            "Document registered: %s; chars=%s; background=%s",
            file_info.get("original_name"), len(extracted_text), run_background,
        )

        # Insert ONCE before invoking Ollama. This makes the file visible to
        # conversation scoped polling even during a lengthy 25-section run.
        initial_processing = dict(processing)
        if should_analyze:
            initial_processing["status"] = "processing"
        await run_in_threadpool(
            register_file,
            file_info=file_info,
            processing=initial_processing,
            conversation_id=conversation_id,
            category=category,
            document_summary=None,
        )

        if run_background:
            background_tasks.add_task(
                run_background_document_analysis,
                file_info["file_id"],
                file_info["original_name"],
                extracted_text,
            )
            return {
                "file_id": file_info["file_id"],
                "conversation_id": conversation_id,
                "original_name": file_info["original_name"],
                "extension": extension,
                "size_bytes": file_info["size_bytes"],
                "processing_status": "processing",
                "message": "File registered. AI analysis is running in the background.",
                "chunks_indexed": 0,
                "preview": processing.get("preview"),
                "document_summary": None,
                "document_summary_status": "processing",
                "document_summary_error": None,
                "indexing_error": None,
                "background_processing": True,
            }

        if should_analyze:
            # Small-document backward-compatible path. The work is offloaded
            # from the FastAPI event loop, as in the original implementation.
            finalized = await run_in_threadpool(
                finalize_registered_document,
                file_info["file_id"],
                file_info["original_name"],
                extracted_text,
            )
        else:
            chunk_count = 0
            indexing_error = None
            if extracted_text and processing.get("status") in {"processed", "previewed"}:
                try:
                    chunk_count = await run_in_threadpool(
                        index_document, file_info["file_id"], extracted_text
                    )
                except Exception as exc:
                    indexing_error = str(exc)
                    logger.exception("Indexing failed for file %s", file_info["file_id"])
            finalized = {
                "document_summary": None,
                "document_summary_status": "not_applicable",
                "document_summary_error": None,
                "chunks_indexed": chunk_count,
                "indexing_error": indexing_error,
            }

        return {
            "file_id": file_info["file_id"],
            "conversation_id": conversation_id,
            "original_name": file_info["original_name"],
            "extension": extension,
            "size_bytes": file_info["size_bytes"],
            "processing_status": "processed" if should_analyze and finalized["document_summary_status"] == "generated" else (
                "analysis_failed" if should_analyze else processing.get("status", "stored")
            ),
            "message": processing.get("message", ""),
            "preview": processing.get("preview"),
            "background_processing": False,
            **finalized,
        }

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload or processing failed")
        raise HTTPException(
            status_code=500, detail=f"Upload or processing failed: {exc}"
        ) from exc
    finally:
        await file.close()


# ============================================================
# CONVERSATIONAL ASSISTANT
# ============================================================

@app.post("/chat")
def chat(
    request: ChatRequest,
    x_api_key: Optional[str] = Header(default=None),
):
    """
    Handle follow-up questions using conversation history
    and optionally selected uploaded files.
    """

    check_api_key(x_api_key)

    question = request.message.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    conversation_id = request.conversation_id

    try:
        # Create a conversation when one was not supplied.
        if conversation_id:
            if not conversation_exists(conversation_id):
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )
        else:
            conversation_id = create_conversation(
                question[:80] or "New conversation"
            )

        # Validate file IDs and ensure they belong to this conversation.
        safe_file_ids = get_safe_file_ids(
            conversation_id,
            request.file_ids,
        )

        # Retrieve history before adding the current message.
        history = get_messages(
            conversation_id,
            limit=20,
        )

        add_message(
            conversation_id,
            "user",
            question,
        )

        # The orchestrator selects SQL, document retrieval,
        # academic research, or a combined response.
        result = answer_message(
            question=question,
            history=history,
            file_ids=safe_file_ids,
            conversation_id=conversation_id,
        )

        add_message(
            conversation_id,
            "assistant",
            result["answer"],
            metadata_json=build_message_metadata(result),
        )

        result["conversation_id"] = conversation_id

        return result

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Chat request failed: {exc}",
        ) from exc
