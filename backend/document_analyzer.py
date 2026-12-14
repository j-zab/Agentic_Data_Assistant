
import json
import re

from backend.llm import chat
from retrieval.chunking import chunk_text


# ============================================================
# CONFIGURATION
# ============================================================

JSON_REPAIR_ATTEMPTS = 2

DOCUMENT_ANALYSIS_SYSTEM_PROMPT = """
You are the document analysis assistant for SymbioVector.

Your task is to analyse uploaded documents and produce accurate,
useful summaries based exclusively on the supplied document content.

RULES:

1. Never invent information, findings, statistics, or conclusions.
2. Do not introduce external information.
3. Clearly distinguish findings from recommendations.
4. If information is missing, state that it is not specified.
5. Preserve important names, figures, dates, and terminology.
6. Identify methodology only when the document describes one.
7. Explain the document in clear, professional natural language.
8. Do not assume every document concerns mosquito research.
9. Only describe relevance to SymbioVector when supported by
   the document content.
10. Return valid JSON only. Do not use Markdown code fences.
11. Use double quotes for all JSON keys and string values.
12. Escape quotation marks and special characters correctly.
13. Do not include trailing commas.
14. Do not omit commas between JSON fields.

Use this JSON structure:

{{
    "overview": "A concise explanation of the document.",
    "main_topics": [],
    "key_findings": [],
    "methodology": "Description or Not specified.",
    "important_data": [],
    "symbiovector_relevance": "Explanation or Not established.",
    "suggested_questions": []
}}
"""


CHUNK_ANALYSIS_PROMPT = """
Analyse the following section of an uploaded document.

Extract:
- Main topics
- Important findings
- Methodology, if present
- Important numerical data and statistics
- Relevant names, dates and terminology

Do not write a general summary of the entire document.
Analyse only the supplied section.

Return valid JSON only.

Use this structure:

{{
    "overview": "",
    "main_topics": [],
    "key_findings": [],
    "methodology": "",
    "important_data": [],
    "symbiovector_relevance": "",
    "suggested_questions": []
}}

DOCUMENT SECTION:

{content}
"""


FINAL_ANALYSIS_PROMPT = """
You are consolidating the analysis of multiple sections of one
uploaded document.

Use the section analyses below to produce ONE coherent overview
of the original document.

Avoid repetition.
Do not invent missing information.
Do not mistake a statement from one section for the overall
conclusion of the document.

Return valid JSON using exactly this structure:

{{
    "overview": "",
    "main_topics": [],
    "key_findings": [],
    "methodology": "",
    "important_data": [],
    "symbiovector_relevance": "",
    "suggested_questions": []
}}

SECTION ANALYSES:

{analyses}
"""


# ============================================================
# JSON EXTRACTION
# ============================================================

def _extract_json(response: str) -> dict:
    """
    Extract and validate a JSON object from an AI response.

    Supports:
    - Plain JSON responses.
    - JSON inside Markdown code fences.
    - JSON surrounded by explanatory text.
    """

    if not isinstance(response, str) or not response.strip():
        raise ValueError("The AI returned an empty response.")

    cleaned = response.strip()

    # Remove Markdown code fences where present.
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```\s*$",
        "",
        cleaned,
    )

    decoder = json.JSONDecoder()

    # First attempt: parse the entire response.
    try:
        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

        raise ValueError(
            "Document analysis must be a JSON object."
        )

    except json.JSONDecodeError:
        pass

    # Second attempt: locate and decode a JSON object inside
    # surrounding explanatory text.
    for match in re.finditer(r"\{", cleaned):

        try:
            result, _ = decoder.raw_decode(
                cleaned[match.start():]
            )

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            continue

    raise ValueError(
        "The AI response did not contain a valid JSON object. "
        "The response may contain malformed or incomplete JSON."
    )


# ============================================================
# JSON NORMALISATION
# ============================================================

def _normalise_analysis(data: dict) -> dict:
    """
    Ensure the AI response follows the expected structure
    and data types.
    """

    if not isinstance(data, dict):
        raise ValueError(
            "Document analysis must be a dictionary."
        )

    def safe_list(value):
        if isinstance(value, list):
            return value

        if value is None:
            return []

        return [str(value)]

    return {
        "overview": str(
            data.get("overview") or ""
        ),

        "main_topics": safe_list(
            data.get("main_topics")
        ),

        "key_findings": safe_list(
            data.get("key_findings")
        ),

        "methodology": str(
            data.get("methodology") or "Not specified."
        ),

        "important_data": safe_list(
            data.get("important_data")
        ),

        "symbiovector_relevance": str(
            data.get(
                "symbiovector_relevance"
            ) or "Not established by the document."
        ),

        "suggested_questions": safe_list(
            data.get("suggested_questions")
        ),
    }


# ============================================================
# JSON REPAIR AND RETRY
# ============================================================

def _repair_json_response(
    original_response: str,
    error_message: str,
    context: str,
) -> str:
    """
    Ask Qwen3 to correct malformed JSON.

    The model must preserve the original information and
    return only valid JSON.
    """

    repair_prompt = """
The previous AI response could not be interpreted as valid JSON.

Your task is to correct its JSON formatting.

IMPORTANT RULES:

1. Preserve all original information and meaning.
2. Do not invent new findings or information.
3. Do not summarise or remove important content.
4. Correct missing commas, quotation marks and brackets.
5. Escape quotation marks inside string values.
6. Use valid JSON syntax.
7. Return one JSON object only.
8. Do not include Markdown code fences.
9. Do not include explanations before or after the JSON.

Context: {context}

JSON ERROR:
{error}

ORIGINAL RESPONSE:
{response}

Return the corrected JSON object now.
""".format(
        context=context,
        error=error_message,
        response=original_response,
    )

    return chat(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a JSON formatting correction assistant. "
                    "Return valid JSON only. Preserve the original "
                    "information without inventing content."
                ),
            },
            {
                "role": "user",
                "content": repair_prompt,
            },
        ],
        temperature=0.0,
        num_predict=1200,
    )


def _parse_with_retry(
    response: str,
    context: str,
) -> dict:
    """
    Parse AI-generated JSON and retry if the first response
    contains malformed JSON.

    Allows the original response plus up to
    JSON_REPAIR_ATTEMPTS repair attempts.
    """

    last_error = None
    current_response = response

    for attempt in range(JSON_REPAIR_ATTEMPTS + 1):

        try:
            result = _extract_json(current_response)

            return result

        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc

            if attempt >= JSON_REPAIR_ATTEMPTS:
                break

            print(
                f"{context}: Invalid JSON detected. "
                f"Attempting repair {attempt + 1}/"
                f"{JSON_REPAIR_ATTEMPTS}...",
                flush=True,
            )

            current_response = _repair_json_response(
                original_response=current_response,
                error_message=str(exc),
                context=context,
            )

    raise ValueError(
        f"{context}: JSON validation failed after "
        f"{JSON_REPAIR_ATTEMPTS} repair attempts. "
        f"Last error: {last_error}"
    ) from last_error


# ============================================================
# DOCUMENT SECTION ANALYSIS
# ============================================================

def _analyse_chunk(
    chunk: str,
    index: int,
    total: int,
) -> dict:
    """
    Analyse one document section using the configured Ollama model.

    Automatically retries malformed JSON responses.
    """

    context = f"Document section {index + 1} of {total}"

    print(
        f"\n[{index + 1}/{total}] Analysing document section...",
        flush=True,
    )

    prompt = CHUNK_ANALYSIS_PROMPT.format(
        content=chunk
    )

    response = chat(
        messages=[
            {
                "role": "system",
                "content": DOCUMENT_ANALYSIS_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.1,
        num_predict=1000,
    )

    result = _parse_with_retry(
        response=response,
        context=context,
    )

    print(
        f"[{index + 1}/{total}] Section analysis completed.",
        flush=True,
    )

    return _normalise_analysis(result)


# ============================================================
# FINAL DOCUMENT ANALYSIS
# ============================================================

def _consolidate_analyses(
    section_analyses: list,
    original_name: str,
) -> dict:
    """
    Consolidate individual section analyses into one
    coherent document summary.

    Includes JSON repair and retry.
    """

    print(
        "\nConsolidating document section analyses...",
        flush=True,
    )

    consolidation_input = json.dumps(
        section_analyses,
        ensure_ascii=False,
        indent=2,
    )

    final_prompt = FINAL_ANALYSIS_PROMPT.format(
        analyses=consolidation_input
    )

    response = chat(
        messages=[
            {
                "role": "system",
                "content": DOCUMENT_ANALYSIS_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"DOCUMENT NAME: {original_name}\n\n"
                    f"{final_prompt}"
                ),
            },
        ],
        temperature=0.1,
        num_predict=1600,
    )

    result = _parse_with_retry(
        response=response,
        context="Final document consolidation",
    )

    return _normalise_analysis(result)


# ============================================================
# MAIN DOCUMENT ANALYSIS FUNCTION
# ============================================================

def analyse_document(
    extracted_text: str,
    original_name: str = "Uploaded document",
) -> dict:
    """
    Generate a natural-language overview of an uploaded document.

    Long documents are divided into sections.

    Each section is analysed independently, and the results
    are consolidated into one final document analysis.

    Malformed JSON responses are automatically retried.
    """

    if not extracted_text or not extracted_text.strip():
        raise ValueError(
            "There is no extracted document text to analyse."
        )

    cleaned_text = extracted_text.strip()

    chunks = chunk_text(cleaned_text)

    if not chunks:
        raise ValueError(
            "Document text could not be divided into sections."
        )

    print("\nDOCUMENT ANALYSIS STARTED", flush=True)

    print(
        f"Document: {original_name}",
        flush=True,
    )

    print(
        f"Total sections: {len(chunks)}",
        flush=True,
    )

    section_analyses = []

    # --------------------------------------------------------
    # Analyse each document section independently.
    # --------------------------------------------------------

    for index, chunk in enumerate(chunks):

        analysis = _analyse_chunk(
            chunk=chunk,
            index=index,
            total=len(chunks),
        )

        section_analyses.append({
            "section": index + 1,
            "analysis": analysis,
        })

    # --------------------------------------------------------
    # Consolidate all section analyses.
    # --------------------------------------------------------

    result = _consolidate_analyses(
        section_analyses=section_analyses,
        original_name=original_name,
    )

    # --------------------------------------------------------
    # Attach document metadata.
    # --------------------------------------------------------

    result["document_name"] = original_name

    result["sections_analysed"] = len(chunks)

    print(
        "\nDocument analysis completed successfully.",
        flush=True,
    )

    return result
