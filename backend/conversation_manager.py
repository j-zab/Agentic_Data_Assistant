
import uuid
from sqlalchemy import text

from database.connection import get_engine


# ============================================================
# CREATE CONVERSATION
# ============================================================

def create_conversation(title: str = "New conversation") -> str:
    """Create a new conversation and return its ID."""

    conversation_id = str(uuid.uuid4())

    with get_engine().begin() as connection:
        connection.execute(
            text("""
                INSERT INTO dbo.sv_conversations (
                    conversation_id, title, created_at, updated_at
                )
                VALUES (
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id),
                    :title,
                    SYSUTCDATETIME(),
                    SYSUTCDATETIME()
                )
            """),
            {
                "id": conversation_id,
                "title": title[:300],
            },
        )

    return conversation_id


# ============================================================
# LIST CONVERSATIONS
# ============================================================

def list_conversations(limit: int = 50) -> list[dict]:
    """Return recent conversations, newest first."""

    limit = max(1, min(limit, 100))

    with get_engine().connect() as connection:
        rows = connection.execute(
            text("""
                SELECT TOP (:limit)
                    CONVERT(NVARCHAR(36), conversation_id)
                        AS conversation_id,
                    title,
                    created_at,
                    updated_at
                FROM dbo.sv_conversations
                ORDER BY updated_at DESC
            """),
            {"limit": limit},
        ).mappings().all()

    return [dict(row) for row in rows]


# ============================================================
# CHECK CONVERSATION EXISTS
# ============================================================

def conversation_exists(conversation_id: str) -> bool:
    """Validate a conversation ID and check whether it exists."""

    try:
        parsed_id = str(uuid.UUID(conversation_id))
    except (ValueError, TypeError, AttributeError):
        return False

    with get_engine().connect() as connection:
        value = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM dbo.sv_conversations
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        ).scalar_one()

    return value > 0


# ============================================================
# ADD MESSAGE
# ============================================================

def add_message(
    conversation_id: str,
    role: str,
    content: str,
    metadata_json: str = "{}",
) -> None:
    """Save a message and update the conversation timestamp."""

    if role not in {"user", "assistant", "system"}:
        raise ValueError("Invalid message role.")

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().begin() as connection:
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
                    :role,
                    :content,
                    :metadata,
                    SYSUTCDATETIME()
                )
            """),
            {
                "id": parsed_id,
                "role": role,
                "content": content,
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
            {"id": parsed_id},
        )


# ============================================================
# GET CONVERSATION MESSAGES
# ============================================================

def get_messages(
    conversation_id: str,
    limit: int = 100,
) -> list[dict]:
    """Return the most recent messages in chronological order."""

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    limit = max(1, min(limit, 500))
    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().connect() as connection:
        rows = connection.execute(
            text("""
                SELECT *
                FROM (
                    SELECT TOP (:limit)
                        message_id,
                        role,
                        content,
                        metadata_json,
                        created_at
                    FROM dbo.sv_conversation_messages
                    WHERE conversation_id =
                        TRY_CONVERT(UNIQUEIDENTIFIER, :id)
                    ORDER BY message_id DESC
                ) AS recent
                ORDER BY message_id ASC
            """),
            {
                "id": parsed_id,
                "limit": limit,
            },
        ).mappings().all()

    return [
        {
            "message_id": row["message_id"],
            "role": row["role"],
            "content": row["content"],
            "metadata_json": row["metadata_json"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


# ============================================================
# GET CONVERSATION DETAILS
# ============================================================

def get_conversation(conversation_id: str) -> dict:
    """Return conversation information and its saved messages."""

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().connect() as connection:
        row = connection.execute(
            text("""
                SELECT
                    CONVERT(NVARCHAR(36), conversation_id)
                        AS conversation_id,
                    title,
                    created_at,
                    updated_at
                FROM dbo.sv_conversations
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        ).mappings().one()

    result = dict(row)
    result["messages"] = get_messages(parsed_id)

    return result


# ============================================================
# RENAME CONVERSATION
# ============================================================

def rename_conversation(
    conversation_id: str,
    title: str,
) -> None:
    """Rename an existing conversation."""

    title = title.strip()

    if not title:
        raise ValueError("Conversation title cannot be empty.")

    if len(title) > 300:
        raise ValueError(
            "Conversation title cannot exceed 300 characters."
        )

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().begin() as connection:
        connection.execute(
            text("""
                UPDATE dbo.sv_conversations
                SET title = :title,
                    updated_at = SYSUTCDATETIME()
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {
                "id": parsed_id,
                "title": title,
            },
        )


# ============================================================
# CLEAR CONVERSATION MESSAGES
# ============================================================

def clear_conversation(conversation_id: str) -> None:
    """
    Delete all messages but preserve the conversation record
    and its uploaded files.
    """

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().begin() as connection:
        connection.execute(
            text("""
                DELETE FROM dbo.sv_conversation_messages
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        )

        connection.execute(
            text("""
                UPDATE dbo.sv_conversations
                SET updated_at = SYSUTCDATETIME()
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        )


# ============================================================
# DELETE CONVERSATION
# ============================================================

def delete_conversation(conversation_id: str) -> None:
    """
    Permanently delete a conversation and its messages.

    Uploaded files are deliberately not deleted here.
    """

    if not conversation_exists(conversation_id):
        raise KeyError("Conversation does not exist.")

    parsed_id = str(uuid.UUID(conversation_id))

    with get_engine().begin() as connection:
        # Delete child messages before deleting the conversation.
        connection.execute(
            text("""
                DELETE FROM dbo.sv_conversation_messages
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        )

        connection.execute(
            text("""
                DELETE FROM dbo.sv_conversations
                WHERE conversation_id =
                    TRY_CONVERT(UNIQUEIDENTIFIER, :id)
            """),
            {"id": parsed_id},
        )
