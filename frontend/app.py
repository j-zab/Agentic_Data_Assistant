import json
import sys
from urllib.parse import urlparse
from pathlib import Path

import requests
import streamlit as st


# ============================================================
# MAKE PROJECT ROOT IMPORTABLE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from config.settings import (
    API_BASE_URL,
    API_REQUEST_TIMEOUT_SECONDS,
    SYMBIOVECTOR_API_KEY,
    OLLAMA_MODEL,
    DB_SERVER,
    DB_NAME,
    DB_SCHEMA,
    MAX_ROWS,
)

from database.schema import (
    get_database_schema,
    refresh_database_schema,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SymbioVector AI Query",
    page_icon="🦟",
    layout="wide",
)


# ============================================================
# API CONFIGURATION
# ============================================================

API_URL = API_BASE_URL.rstrip("/")

# Ollama analysis is completed within /upload, and may take several minutes.
# Use a separate upload read timeout from the short API GET timeout.
UPLOAD_TIMEOUT_SECONDS = max(8000, int(API_REQUEST_TIMEOUT_SECONDS))
RESEARCH_TIMEOUT_SECONDS = max(600, int(API_REQUEST_TIMEOUT_SECONDS))

HEADERS = (
    {"X-API-Key": SYMBIOVECTOR_API_KEY}
    if SYMBIOVECTOR_API_KEY
    else {}
)


# ============================================================
# API HELPERS
# ============================================================

def api_get(path: str) -> dict:
    """Send a GET request to the FastAPI backend."""

    response = requests.get(
        f"{API_URL}{path}",
        headers=HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def api_post(
    path: str,
    payload: dict,
    timeout_seconds: int | None = None,
) -> dict:
    """Send a JSON POST request to the FastAPI backend."""

    response = requests.post(
        f"{API_URL}{path}",
        json=payload,
        headers=HEADERS,
        timeout=(15, timeout_seconds or API_REQUEST_TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    return response.json()


def api_patch(
    path: str,
    payload: dict,
) -> dict:
    """Send a JSON PATCH request to the FastAPI backend."""

    response = requests.patch(
        f"{API_URL}{path}",
        json=payload,
        headers=HEADERS,
        timeout=30,
    )
    response.raise_for_status()

    if response.content:
        return response.json()

    return {}


def api_delete(path: str) -> dict:
    """Send a DELETE request to the FastAPI backend."""

    response = requests.delete(
        f"{API_URL}{path}",
        headers=HEADERS,
        timeout=30,
    )
    response.raise_for_status()

    if response.content:
        return response.json()

    return {}


def create_new_conversation() -> str:
    """Create a conversation and return its ID."""

    result = api_post(
        "/conversations",
        {"title": "New conversation"},
    )
    return result["conversation_id"]


def get_conversation_detail(
    conversation_id: str,
) -> dict:
    """Retrieve saved messages and files for a conversation."""

    return api_get(
        f"/conversations/{conversation_id}"
    )


def get_api_error_message(error: Exception) -> str:
    """Extract a useful error message from an API exception."""

    if isinstance(error, requests.HTTPError):
        try:
            detail = error.response.json().get("detail")
            if detail:
                return str(detail)
        except (ValueError, AttributeError):
            pass

    return str(error)


# ============================================================
# DOCUMENT ANALYSIS DISPLAY HELPERS
# ============================================================

def normalize_document_summary(summary):
    """
    Normalize document summaries returned as dictionaries,
    JSON strings, partial JSON, or plain text.

    Returns:
        normalized_summary,
        raw_text,
        parse_status
    """

    if summary is None:
        return None, None, "empty"

    if isinstance(summary, dict):
        return summary, None, "valid"

    if isinstance(summary, list):
        return {
            "section_analyses": summary
        }, None, "valid"

    if not isinstance(summary, str):
        return {
            "raw_analysis": str(summary)
        }, None, "unsupported_type"

    summary = summary.strip()

    if not summary:
        return None, None, "empty"

    # First attempt: normal JSON parsing.
    try:
        parsed = json.loads(summary)

        if isinstance(parsed, dict):
            return parsed, None, "valid"

        if isinstance(parsed, list):
            return {
                "section_analyses": parsed
            }, None, "valid"

        return {
            "raw_analysis": parsed
        }, None, "valid"

    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # Second attempt: remove Markdown JSON code fences.
    cleaned = summary

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1)
        cleaned = cleaned.replace("```", "")
        cleaned = cleaned.strip()

        try:
            parsed = json.loads(cleaned)

            if isinstance(parsed, dict):
                return parsed, summary, "recovered"

            if isinstance(parsed, list):
                return {
                    "section_analyses": parsed
                }, summary, "recovered"

        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # Third attempt: try to recover a JSON object from the response.
    json_start = cleaned.find("{")
    json_end = cleaned.rfind("}")

    if json_start >= 0 and json_end > json_start:
        candidate = cleaned[json_start:json_end + 1]

        try:
            parsed = json.loads(candidate)

            if isinstance(parsed, dict):
                return parsed, summary, "recovered"

        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # Do not discard a malformed or incomplete analysis.
    return None, summary, "raw_text"


def render_analysis_value(value):
    """Render different analysis value types safely."""

    if value is None:
        return

    if isinstance(value, list):
        if not value:
            return

        for entry in value:
            if isinstance(entry, dict):
                st.json(entry)
            elif isinstance(entry, list):
                render_analysis_value(entry)
            else:
                st.markdown(f"- {entry}")

        return

    if isinstance(value, dict):
        st.json(value)
        return

    if isinstance(value, str):
        st.write(value)
        return

    st.write(value)


def render_document_summary(
    original_name,
    summary,
    status=None,
    error=None,
):
    """
    Render document analysis without discarding partial analysis.

    The display supports:
    - Structured JSON analysis
    - JSON strings
    - Partial or malformed JSON
    - Plain text analysis
    - Section-level analyses
    - Failed final consolidation
    """

    st.markdown(
        f"#### AI document analysis: {original_name}"
    )

    if status == "not_applicable":
        st.caption(
            "AI document analysis is not applicable to this file type."
        )
        return

    normalized_summary, raw_text, parse_status = (
        normalize_document_summary(summary)
    )

    # Show the analysis failure warning without immediately
    # returning if partial analysis is available.
    if status == "failed":
        st.warning(
            "The file was uploaded successfully, but the AI analysis "
            "did not complete successfully. Any partial analysis "
            "returned by the backend is displayed below."
        )

    elif status == "processing":
        st.info(
            "Document analysis is still processing."
        )

    elif status == "generated":
        st.success(
            "Document analysis completed."
        )

    # Display analysis errors separately.
    if error:
        with st.expander(
            "View document analysis error",
            expanded=False,
        ):
            st.code(str(error))

    # No structured summary returned.
    if normalized_summary is None and not raw_text:
        st.info(
            "No AI-generated document summary was returned. "
            "The uploaded document may still be available for "
            "questions through document retrieval."
        )
        return

    # The model returned malformed, partial, or plain-text content.
    if raw_text:
        if parse_status == "raw_text":
            st.warning(
                "The document analysis response was not valid JSON. "
                "The available raw analysis is displayed instead."
            )

        elif parse_status == "recovered":
            st.info(
                "The analysis response was partially recovered. "
                "The recovered structured content and original response "
                "are available below."
            )

        with st.expander(
            "Available raw document analysis",
            expanded=True,
        ):
            st.text_area(
                "Raw analysis output",
                value=raw_text,
                height=350,
                key=f"raw_document_analysis_{original_name}",
            )

    if normalized_summary is None:
        return

    if not isinstance(normalized_summary, dict):
        st.write(normalized_summary)
        return

    # Main summary fields.
    fields = [
        ("overview", "Overview"),
        ("main_topics", "Main topics"),
        ("key_findings", "Key findings"),
        ("methodology", "Methodology"),
        ("important_data", "Important data, figures and dates"),
        ("symbiovector_relevance", "Relevance to SymbioVector"),
        ("suggested_questions", "Suggested follow-up questions"),
    ]

    displayed_fields = set()

    for key, heading in fields:
        value = normalized_summary.get(key)

        if value is None or value == "" or value == []:
            continue

        displayed_fields.add(key)

        st.markdown(f"**{heading}**")
        render_analysis_value(value)

    # Support alternative names or partial summary structures.
    alternative_fields = {
        "summary": "Summary",
        "document_summary": "Document summary",
        "analysis": "Analysis",
        "partial_analysis": "Partial analysis",
        "raw_analysis": "Raw analysis",
        "section_analyses": "Section analyses",
        "sections": "Sections",
        "section_analysis": "Section analysis",
        "conclusions": "Conclusions",
        "recommendations": "Recommendations",
        "research_gaps": "Research gaps",
        "limitations": "Limitations",
        "keywords": "Keywords",
        "key_terms": "Key terms",
    }

    for key, heading in alternative_fields.items():
        value = normalized_summary.get(key)

        if (
            value is None
            or value == ""
            or value == []
            or key in displayed_fields
        ):
            continue

        st.markdown(f"**{heading}**")

        if isinstance(value, list) and len(value) > 5:
            with st.expander(
                f"View {heading.lower()} ({len(value)} items)",
                expanded=False,
            ):
                render_analysis_value(value)
        else:
            render_analysis_value(value)

    # Display section-level analysis results when available.
    section_data = (
        normalized_summary.get("section_analyses")
        or normalized_summary.get("sections")
        or normalized_summary.get("section_analysis")
    )

    if isinstance(section_data, list):
        st.markdown("**Section-level analysis**")

        for index, section in enumerate(section_data, start=1):
            if isinstance(section, dict):
                section_title = (
                    section.get("section_title")
                    or section.get("title")
                    or section.get("name")
                    or f"Section {index}"
                )

                with st.expander(
                    str(section_title),
                    expanded=False,
                ):
                    render_analysis_value(section)

            else:
                with st.expander(
                    f"Section {index}",
                    expanded=False,
                ):
                    render_analysis_value(section)

    # Display section count if available.
    sections_analysed = (
        normalized_summary.get("sections_analysed")
        or normalized_summary.get("section_count")
        or normalized_summary.get("total_sections")
    )

    if sections_analysed is not None:
        st.caption(
            f"Document sections analysed: {sections_analysed}"
        )

    # Preserve and display any other returned fields that have
    # not been explicitly handled above.
    handled_keys = {
        key for key, _ in fields
    } | set(alternative_fields.keys()) | {
        "sections_analysed",
        "section_count",
        "total_sections",
    }

    remaining_fields = {
        key: value
        for key, value in normalized_summary.items()
        if key not in handled_keys
        and value is not None
        and value != ""
        and value != []
    }

    if remaining_fields:
        with st.expander(
            "Additional analysis information",
            expanded=False,
        ):
            for key, value in remaining_fields.items():
                st.markdown(
                    f"**{str(key).replace('_', ' ').title()}**"
                )
                render_analysis_value(value)


# ============================================================
# ACADEMIC RESEARCH DISPLAY
# ============================================================

def parse_message_metadata(value) -> dict:
    """Parse saved conversation metadata without crashing on older records."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            pass
    return {}


def safe_publication_url(value: str) -> str | None:
    """Allow only absolute HTTP(S) links for publication navigation."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or any(ord(ch) < 32 for ch in value):
        return None
    parsed = urlparse(value)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        return None
    if parsed.username or parsed.password:
        return None
    return value


def render_research_results(research: dict, *, saved_preview: bool = False) -> None:
    """Display research response or saved publication previews in a chat."""
    if not isinstance(research, dict):
        return

    status = str(research.get("research_status") or "unknown")
    publications = research.get("publications") or []
    if not isinstance(publications, list):
        publications = []

    total = research.get("result_count", len(publications))
    st.markdown("**Academic research results**")
    st.caption(f"Search status: {status} · Publications: {total}")

    if status in {"failed", "missing_conversation_id", "invalid_file_scope"}:
        st.warning("Academic research did not complete. See the answer above for details.")
    elif status == "partial":
        st.info("Some academic providers were unavailable; available results are shown.")
    elif status == "no_queries":
        st.info("No useful research queries could be generated.")

    if saved_preview and research.get("publications_truncated_in_history"):
        st.caption(
            "Only the first 20 publication previews were saved in chat history. "
            "The original search returned more results."
        )

    queries = research.get("research_queries") or []
    provider_status = research.get("provider_status") or {}
    document_names = research.get("document_names") or []
    with st.expander("Search details and provider status"):
        if document_names:
            st.write("Documents used:")
            for name in document_names:
                st.write(f"• {name}")
        if queries:
            st.write("Generated queries:")
            for q in queries:
                st.write(f"• {q}")
        if isinstance(provider_status, dict) and provider_status:
            st.write("Academic databases:")
            for provider, details in provider_status.items():
                if not isinstance(details, dict):
                    continue
                provider_state = details.get("status", "unknown")
                count = details.get("result_count", 0)
                st.write(f"{provider}: {provider_state} ({count} raw results)")
                errors = details.get("errors") or []
                if not errors and details.get("error"):
                    errors = [details["error"]]
                for error in errors[:2]:
                    st.caption(str(error))

    if not publications:
        st.info("No publication records are available for this search.")
        return

    st.caption(f"Showing {len(publications)} publication records")
    for index, publication in enumerate(publications, start=1):
        if not isinstance(publication, dict):
            continue
        title = str(publication.get("title") or "Untitled publication")
        year = publication.get("publication_year") or "Year unknown"
        journal = publication.get("journal") or "Journal not specified"
        with st.expander(f"{index}. {title} ({year})", expanded=(index == 1)):
            authors = publication.get("authors") or []
            if isinstance(authors, list):
                authors = ", ".join(str(author) for author in authors if author)
            st.write("**Authors:**", authors or "Not listed")
            st.write("**Journal:**", journal)
            doi = publication.get("doi")
            if doi:
                st.write("**DOI:**", str(doi))
            source = publication.get("database") or publication.get("source")
            if isinstance(source, str) and source:
                st.caption(f"Provider: {source}")
            abstract = publication.get("abstract")
            st.write("**Abstract:**", abstract or "Not available from this provider")
            url = safe_publication_url(publication.get("url"))
            if not url and doi:
                doi_text = str(doi).strip()
                if doi_text.startswith("10.") and "/" in doi_text:
                    url = safe_publication_url(f"https://doi.org/{doi_text}")
            if url:
                st.link_button("Open publication", url)


def render_literature_comparison(result: dict, message_id=None) -> None:
    """Display saved or live abstract-level comparisons with citations."""
    comparison = result.get("literature_comparison") or {}
    if not isinstance(comparison, dict):
        return
    st.markdown("### Literature comparison")
    status = str(comparison.get("status") or "unknown")
    st.caption(f"Comparison status: {status} · Abstract-level evidence only")
    summary = comparison.get("summary")
    if summary:
        st.write(summary)
    if status in {"failed", "missing_documents", "missing_conversation_id", "invalid_file_scope"}:
        st.warning("No verified comparative conclusions were generated.")
    gaps = comparison.get("potential_gaps") or []
    if gaps:
        st.markdown("**Potential research gaps to investigate**")
        for gap in gaps:
            st.markdown(f"- {gap}")
        st.caption("These are hypotheses, not proof that a question has never been studied.")
    rows = comparison.get("comparisons") or []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "Untitled publication")
        relation = str(row.get("relation") or "insufficient_evidence").replace("_", " ")
        with st.expander(f"{index}. {title} — {relation}", expanded=(index == 1)):
            for key, label in (
                ("document_evidence", "Uploaded document evidence"),
                ("publication_evidence", "Published abstract evidence"),
                ("methods_comparison", "Methods comparison"),
                ("findings_comparison", "Findings comparison"),
                ("potential_gap", "Potential research gap"),
                ("limitations", "Limitations"),
            ):
                if row.get(key):
                    st.markdown(f"**{label}**")
                    st.write(row[key])
            url = safe_publication_url(row.get("url"))
            if not url and str(row.get("doi") or "").startswith("10."):
                url = safe_publication_url(f"https://doi.org/{row['doi']}")
            if url:
                st.link_button(
                    "Open cited publication",
                    url,
                    key=f"cmp_{message_id}_{index}",
                )
    limitations = comparison.get("limitations") or []
    if limitations:
        with st.expander("Evidence limitations and verification"):
            for item in limitations:
                st.write(f"• {item}")


# ============================================================
# SESSION STATE
# ============================================================

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None

if "editing_message_id" not in st.session_state:
    st.session_state.editing_message_id = None

if "recent_upload_results" not in st.session_state:
    st.session_state.recent_upload_results = []

if "recent_upload_conversation_id" not in st.session_state:
    st.session_state.recent_upload_conversation_id = None

if "latest_research_response" not in st.session_state:
    st.session_state.latest_research_response = None


# ============================================================
# TITLE
# ============================================================

st.title("🦟 SymbioVector AI Query")

st.caption(
    "Ask questions about surveillance databases, research documents, "
    "spreadsheets, and biological data."
)

st.write(
    """
SymbioVector connects natural-language questions with your database
and uploaded research materials. Ask follow-up questions in the same
conversation to continue your analysis.
"""
)


# ============================================================
# SIDEBAR: SYSTEM INFORMATION
# ============================================================

with st.sidebar:
    st.header("System Information")

    st.write(f"**LLM:** `{OLLAMA_MODEL}`")
    st.write(f"**Database:** `{DB_NAME}`")
    st.write(f"**Server:** `{DB_SERVER}`")
    st.write(f"**Schema:** `{DB_SCHEMA}`")
    st.write(f"**Maximum displayed rows:** `{MAX_ROWS}`")
    st.write(f"**API:** `{API_URL}`")

    if st.button(
        "Check API health",
        use_container_width=True,
    ):
        try:
            health = api_get("/health")

            st.success(
                f'API status: {health.get("status", "unknown")}'
            )
            st.json(health)

        except Exception as exc:
            st.error(
                f"API health check failed: "
                f"{get_api_error_message(exc)}"
            )

    st.divider()

    st.subheader("Database Schema")

    if st.button(
        "Refresh database schema",
        use_container_width=True,
    ):
        try:
            refresh_database_schema()
            st.success("Database schema refreshed.")

        except Exception as exc:
            st.error(
                f"Unable to refresh schema: {exc}"
            )

    with st.expander("View detected schema"):
        try:
            schema = get_database_schema()
            st.code(schema, language="text")

        except Exception as exc:
            st.error(str(exc))


# ============================================================
# SIDEBAR: CONVERSATIONS
# ============================================================

with st.sidebar:
    st.divider()
    st.header("Conversations")

    if st.button(
        "＋ New conversation",
        use_container_width=True,
    ):
        try:
            st.session_state.conversation_id = (
                create_new_conversation()
            )
            st.session_state.last_error = None
            st.session_state.editing_message_id = None
            st.rerun()

        except Exception as exc:
            st.error(
                f"Could not create conversation: "
                f"{get_api_error_message(exc)}"
            )

    conversations = []

    try:
        conversation_data = api_get("/conversations")

        conversations = conversation_data.get(
            "conversations",
            [],
        )

        if conversations:
            labels = {}

            for item in conversations:
                title = item.get(
                    "title",
                    "Untitled conversation",
                )
                item_id = item["conversation_id"]

                label = f"{title} · {item_id[:8]}"
                labels[label] = item_id

            label_list = list(labels.keys())

            current_id = st.session_state.conversation_id

            selected_label = next(
                (
                    label
                    for label, item_id in labels.items()
                    if item_id == current_id
                ),
                label_list[0],
            )

            selected = st.selectbox(
                "Open a conversation",
                label_list,
                index=label_list.index(selected_label),
                key="conversation_selector",
            )

            selected_id = labels[selected]

            if selected_id != current_id:
                st.session_state.conversation_id = selected_id
                st.session_state.editing_message_id = None
                st.rerun()

        elif not st.session_state.conversation_id:
            st.session_state.conversation_id = (
                create_new_conversation()
            )
            st.rerun()

    except Exception as exc:
        st.error(
            "Cannot load conversations. Check that the API is running "
            "and the conversation database tables exist. "
            f"Details: {get_api_error_message(exc)}"
        )


# ============================================================
# ENSURE A CONVERSATION EXISTS
# ============================================================

if not st.session_state.conversation_id:
    try:
        st.session_state.conversation_id = (
            create_new_conversation()
        )

    except Exception as exc:
        st.error(
            f"Cannot start a conversation: "
            f"{get_api_error_message(exc)}"
        )
        st.stop()


conversation_id = st.session_state.conversation_id


# ============================================================
# SIDEBAR: MANAGE SELECTED CONVERSATION
# ============================================================

with st.sidebar:
    st.divider()
    st.subheader("Manage conversation")

    selected_conversation = next(
        (
            item
            for item in conversations
            if item.get("conversation_id") == conversation_id
        ),
        {},
    )

    current_title = selected_conversation.get(
        "title",
        "New conversation",
    )

    with st.expander("Rename conversation"):
        new_title = st.text_input(
            "Conversation title",
            value=current_title,
            max_chars=300,
            key=f"rename_title_{conversation_id}",
        )

        if st.button(
            "Save title",
            use_container_width=True,
            key=f"rename_button_{conversation_id}",
        ):
            if not new_title.strip():
                st.warning("Enter a conversation title.")

            else:
                try:
                    api_patch(
                        f"/conversations/{conversation_id}",
                        {"title": new_title.strip()},
                    )

                    st.success("Conversation renamed.")
                    st.rerun()

                except Exception as exc:
                    st.error(
                        f"Could not rename conversation: "
                        f"{get_api_error_message(exc)}"
                    )

    with st.expander("Clear chat history"):
        st.warning(
            "This deletes all messages in this conversation. "
            "The conversation record and uploaded files are preserved."
        )

        confirm_clear = st.checkbox(
            "I confirm that I want to clear this chat.",
            key=f"confirm_clear_{conversation_id}",
        )

        if st.button(
            "Clear chat",
            use_container_width=True,
            disabled=not confirm_clear,
            key=f"clear_button_{conversation_id}",
        ):
            try:
                api_delete(
                    f"/conversations/{conversation_id}/messages"
                )

                st.session_state.editing_message_id = None
                st.success("Chat history cleared.")
                st.rerun()

            except Exception as exc:
                st.error(
                    f"Could not clear chat: "
                    f"{get_api_error_message(exc)}"
                )

    with st.expander("Delete conversation"):
        st.error(
            "This permanently deletes the conversation and its messages. "
            "Uploaded files are not deleted by this action."
        )

        confirm_delete = st.checkbox(
            "I understand this action cannot be undone.",
            key=f"confirm_delete_{conversation_id}",
        )

        if st.button(
            "Permanently delete conversation",
            use_container_width=True,
            disabled=not confirm_delete,
            key=f"delete_button_{conversation_id}",
        ):
            try:
                api_delete(
                    f"/conversations/{conversation_id}"
                )

                st.session_state.conversation_id = None
                st.session_state.editing_message_id = None

                st.session_state.conversation_id = (
                    create_new_conversation()
                )

                st.success("Conversation deleted.")
                st.rerun()

            except Exception as exc:
                st.error(
                    f"Could not delete conversation: "
                    f"{get_api_error_message(exc)}"
                )


# ============================================================
# LOAD CONVERSATION DETAILS
# ============================================================

try:
    detail = get_conversation_detail(conversation_id)

    registered_files = detail.get("files", [])
    messages = detail.get("messages", [])

except Exception as exc:
    st.error(
        f"Could not load conversation details: "
        f"{get_api_error_message(exc)}"
    )
    registered_files = []
    messages = []


# ============================================================
# FILE UPLOADS
# ============================================================

with st.expander(
    "Upload documents or research data",
    expanded=False,
):
    st.write(
        """
Supported formats include PDF, Word, text, Markdown, CSV, Excel,
images, and common video formats. Files are associated with the
current conversation.
"""
    )

    category = st.selectbox(
        "File category",
        [
            "general",
            "research_document",
            "surveillance_data",
            "biological_data",
            "image",
            "video",
        ],
    )

    uploads = st.file_uploader(
        "Choose files",
        type=[
            "pdf",
            "docx",
            "txt",
            "md",
            "pptx",
            "csv",
            "xlsx",
            "xls",
            "png",
            "jpg",
            "jpeg",
            "webp",
            "mp4",
            "avi",
            "mov",
            "mkv",
        ],
        accept_multiple_files=True,
    )

    if st.button(
        "Process selected files",
        type="primary",
    ):
        if not uploads:
            st.warning("Select at least one file.")

        else:
            progress = st.progress(0)
            successful_uploads = 0
            recent_upload_results = []

            for index, uploaded in enumerate(uploads):
                try:
                    response = requests.post(
                        f"{API_URL}/upload",
                        headers=HEADERS,
                        data={
                            "conversation_id": conversation_id,
                            "category": category,
                        },
                        files={
                            "file": (
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type
                                or "application/octet-stream",
                            )
                        },
                        timeout=(15, UPLOAD_TIMEOUT_SECONDS),
                    )

                    response.raise_for_status()
                    result = response.json()

                    # Diagnose the upload-response handoff to Streamlit.
                    # These messages appear in the Streamlit terminal.
                    print(
                        "STREAMLIT UPLOAD RESPONSE RECEIVED:",
                        uploaded.name,
                        flush=True,
                    )

                    print(
                        "HTTP STATUS:",
                        response.status_code,
                        flush=True,
                    )

                    print(
                        "AI SUMMARY STATUS:",
                        result.get("document_summary_status"),
                        flush=True,
                    )

                    print(
                        "SUMMARY PRESENT:",
                        bool(result.get("document_summary")),
                        flush=True,
                    )

                    print(
                        "CONVERSATION ID:",
                        conversation_id,
                        flush=True,
                    )

                    successful_uploads += 1
                    recent_upload_results.append(result)

                    if result.get("document_summary_status") == "processing":
                        st.info(
                            f"AI analysis of {uploaded.name} is running in the "
                            "backend. Its summary will appear under Saved "
                            "document analyses when processing finishes."
                        )

                    st.success(
                        f'{result["original_name"]}: '
                        f'{result.get("message", "Processed")}'
                    )

                    if result.get("chunks_indexed"):
                        st.caption(
                            f'Indexed {result["chunks_indexed"]} '
                            "document chunks."
                        )

                    if result.get("preview") is not None:
                        with st.expander(
                            f'Preview: {result["original_name"]}'
                        ):
                            st.json(result["preview"])

                except requests.Timeout:
                    st.warning(
                        f"The upload request for {uploaded.name} exceeded the "
                        f"{UPLOAD_TIMEOUT_SECONDS}-second response timeout. "
                        "The server may still complete processing and save "
                        "the file. Check the FastAPI terminal and files "
                        "listed for this conversation before uploading it again."
                    )

                except Exception as exc:
                    st.error(
                        f"Could not process {uploaded.name}: "
                        f"{get_api_error_message(exc)}"
                    )

                progress.progress(
                    (index + 1) / len(uploads)
                )

            if successful_uploads:
                st.session_state.recent_upload_results = recent_upload_results
                st.session_state.recent_upload_conversation_id = conversation_id
                st.success(
                    f"Successfully processed {successful_uploads} "
                    f"of {len(uploads)} selected files."
                )
                print(
                    "STREAMLIT: Upload results saved to session state.",
                    flush=True,
                )
                print(
                    "STREAMLIT: Number of completed uploads:",
                    len(st.session_state.recent_upload_results),
                    flush=True,
                )
                # Do not call st.rerun() after a long-running upload.
                # Let this execution continue to the summary renderer.


# ============================================================
# RECENT UPLOAD AI ANALYSIS
# ============================================================

recent_upload_results = st.session_state.get("recent_upload_results", [])
recent_upload_conversation_id = st.session_state.get(
    "recent_upload_conversation_id"
)

# Only show summaries that belong to the active conversation.
if recent_upload_conversation_id != conversation_id:
    recent_upload_results = []

print(
    "STREAMLIT: Rendering document summaries:",
    len(recent_upload_results),
    flush=True,
)
for upload_result in recent_upload_results:
    print(
        "STREAMLIT: Summary to render:",
        upload_result.get("original_name"),
        "Status:",
        upload_result.get("document_summary_status"),
        "Has summary:",
        bool(upload_result.get("document_summary")),
        flush=True,
    )

if recent_upload_results:
    st.divider()
    st.subheader("Uploaded document analysis")
    st.caption(
        "AI-generated summaries are based on the text extracted from each "
        "uploaded document. Review the source document for full context."
    )

    for upload_result in recent_upload_results:
        filename = upload_result.get("original_name", "Uploaded file")
        summary_status = upload_result.get(
            "document_summary_status", "summary status unknown"
        )
        with st.expander(
            f"{filename} — {summary_status}",
            expanded=True,
        ):
            render_document_summary(
                original_name=filename,
                summary=upload_result.get("document_summary"),
                status=upload_result.get("document_summary_status"),
                error=upload_result.get("document_summary_error"),
            )


# ============================================================
# RECOVER SAVED SUMMARIES AFTER LONG UPLOAD / RECONNECTION
# ============================================================

@st.fragment(run_every="10s")
def render_persisted_document_analyses(active_conversation_id: str):
    """Poll the file list; fetch only saved summaries, not extracted text.

    A new Streamlit session can recover results after the original long
    upload request finishes on FastAPI. Requires the scoped API endpoint.
    """
    try:
        current_detail = get_conversation_detail(active_conversation_id)
    except Exception as exc:
        st.caption(f"Saved document summaries are temporarily unavailable: {exc}")
        return

    current_files = current_detail.get("files") or []
    # The original upload response is already presented immediately;
    # avoid displaying it a second time in this same session.
    recent_ids = set()
    if (
        st.session_state.get("recent_upload_conversation_id")
        == active_conversation_id
    ):
        for item in st.session_state.get("recent_upload_results", []):
            # An initial background upload response has no summary yet.
            # Do not exclude it from polling until a summary exists.
            if (
                item.get("document_summary_status") == "generated"
                and item.get("document_summary")
            ):
                recent_ids.add(str(item.get("file_id", "")).lower())

    retrieved = []
    for saved in current_files:
        file_id = saved.get("file_id")
        if not file_id or str(file_id).lower() in recent_ids:
            continue
        if str(saved.get("extension", "")).lower().lstrip(".") not in {
            "pdf", "docx", "txt", "md", "pptx"
        }:
            continue
        try:
            info = api_get(
                f"/conversations/{active_conversation_id}/files/{file_id}/analysis"
            )
        except requests.RequestException:
            continue
        if info.get("document_summary"):
            retrieved.append(info)

    if not retrieved:
        return
    st.divider()
    st.subheader("Saved document analyses")
    st.caption("Recovered from the database; no new AI processing was needed.")
    for info in retrieved:
        name = info.get("original_name") or "Uploaded document"
        with st.expander(name, expanded=True):
            render_document_summary(
                original_name=name,
                summary=info.get("document_summary"),
                status=info.get("document_summary_status"),
            )


render_persisted_document_analyses(conversation_id)


# ============================================================
# SIDEBAR: FILES IN CURRENT CONVERSATION
# ============================================================

with st.sidebar:
    if registered_files:
        with st.expander(
            f"Files in this conversation ({len(registered_files)})",
            expanded=False,
        ):
            for item in registered_files:
                st.write(
                    f'**{item.get("original_name", "Unnamed file")}**'
                )

                st.caption(
                    f'{item.get("processing_status", "unknown")} · '
                    f'{item.get("size_bytes", 0):,} bytes'
                )


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

with st.expander("Example questions"):
    st.markdown(
        """
- How many mosquito collections were made in 2026?
- Which mosquito species were collected most frequently?
- How many mosquito pools tested positive by month?
- Show positive mosquito pools by county.
- Which collection sites had the highest number of mosquitoes?
- Show monthly mosquito collection trends.
- Summarize the findings in my uploaded research document.
- Compare the results in my uploaded spreadsheets.
- Find recent academic studies related to my uploaded document.
- Find publications on molecular surveillance of mosquito-borne pathogens.
- Compare the methods and findings in my uploaded document with published studies and identify potential research gaps.
"""
    )


# ============================================================
# CHAT HISTORY
# ============================================================

st.subheader("Conversation")

user_messages = [
    item
    for item in messages
    if item.get("role") == "user"
]

for item in messages:
    role = item.get("role", "assistant")

    if role not in {"user", "assistant"}:
        continue

    with st.chat_message(role):
        st.markdown(item.get("content", ""))

        if role == "user" and item.get("message_id") is not None:
            if st.button(
                "Edit this question",
                key=f"edit_message_{item['message_id']}",
            ):
                st.session_state.editing_message_id = (
                    item["message_id"]
                )
                st.rerun()

        if role == "assistant":
            metadata = parse_message_metadata(item.get("metadata_json"))
            sql = metadata.get("sql")
            if sql:
                with st.expander("View generated SQL"):
                    st.code(sql, language="sql")

            # Display full results immediately after a live search;
            # use the bounded saved metadata when reopening history.
            if metadata.get("mode") in {"academic_research", "literature_comparison"}:
                live = st.session_state.get("latest_research_response")
                if (
                    isinstance(live, dict)
                    and live.get("conversation_id") == conversation_id
                    and live.get("answer") == item.get("content")
                    and item is messages[-1]
                ):
                    if live.get("mode") == "literature_comparison":
                        render_literature_comparison(
                            live,
                            message_id=item.get("message_id"),
                        )
                    render_research_results(live)
                else:
                    if metadata.get("mode") == "literature_comparison":
                        render_literature_comparison(
                            metadata,
                            message_id=item.get("message_id"),
                        )
                    render_research_results(metadata, saved_preview=True)

            sources = metadata.get("sources", [])
            if sources and metadata.get("mode") not in {"academic_research", "literature_comparison"}:
                with st.expander("Document sources"):
                    for source in sources:
                        if isinstance(source, dict):
                            source_name = source.get(
                                "source", source.get("original_name", "Unknown source")
                            )
                            st.write(f"- {source_name}")
                        else:
                            st.write(f"- {source}")


# ============================================================
# EDIT QUESTION AND REGENERATE
# ============================================================

editing_message_id = st.session_state.editing_message_id

if editing_message_id is not None:
    selected_message = next(
        (
            item
            for item in user_messages
            if item.get("message_id") == editing_message_id
        ),
        None,
    )

    if selected_message is None:
        st.warning(
            "The selected question is no longer available. "
            "Refresh the conversation and try again."
        )
        st.session_state.editing_message_id = None

    else:
        st.divider()
        st.subheader("Edit question and regenerate answer")

        edited_question = st.text_area(
            "Modify your question",
            value=selected_message.get("content", ""),
            height=150,
            key=f"edited_question_{conversation_id}_{editing_message_id}",
        )

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Save edit and regenerate",
                type="primary",
                use_container_width=True,
            ):
                if not edited_question.strip():
                    st.warning("The question cannot be empty.")

                else:
                    try:
                        with st.spinner(
                            "Updating the question and regenerating "
                            "the answer..."
                        ):
                            result = api_post(
                                (
                                    f"/conversations/{conversation_id}"
                                    f"/messages/{editing_message_id}/edit"
                                ),
                                {
                                    "content": edited_question.strip(),
                                    "file_ids": [
                                        item["file_id"]
                                        for item in registered_files
                                        if item.get("file_id")
                                    ],
                                },
                                timeout_seconds=RESEARCH_TIMEOUT_SECONDS,
                            )

                        st.session_state.editing_message_id = None
                        st.success(
                            result.get(
                                "message",
                                "Question updated and answer regenerated.",
                            )
                        )
                        st.rerun()

                    except Exception as exc:
                        st.error(
                            "Could not edit the question or regenerate "
                            f"the answer: {get_api_error_message(exc)}"
                        )

        with col2:
            if st.button(
                "Cancel edit",
                use_container_width=True,
            ):
                st.session_state.editing_message_id = None
                st.rerun()


# ============================================================
# CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask about your database, documents, or research data..."
)

if question:
    file_ids = [
        item["file_id"]
        for item in registered_files
        if item.get("file_id")
    ]

    try:
        with st.spinner(
            "SymbioVector is processing your question..."
        ):
            result = api_post(
                "/chat",
                {
                    "message": question,
                    "conversation_id": conversation_id,
                    "file_ids": file_ids,
                },
                timeout_seconds=RESEARCH_TIMEOUT_SECONDS,
            )

        # Keep the returned conversation ID if the backend
        # creates a new conversation for this request.
        returned_id = result.get("conversation_id")

        if returned_id:
            st.session_state.conversation_id = returned_id

        st.session_state.last_error = None
        st.session_state.latest_research_response = (
            result if result.get("mode") in {"academic_research", "literature_comparison"} else None
        )
        st.rerun()

    except requests.Timeout:
        st.error(
            "The request timed out. The local model or database query "
            "may still be processing. Check the FastAPI terminal before "
            "repeating the request."
        )

    except requests.HTTPError as exc:
        message = get_api_error_message(exc)
        st.error(f"API request failed: {message}")

    except requests.ConnectionError:
        st.error(
            "Unable to connect to the FastAPI backend. "
            f"Check that the API is running at {API_URL}."
        )

    except Exception as exc:
        st.error(
            f"Could not send message: "
            f"{get_api_error_message(exc)}"
        )