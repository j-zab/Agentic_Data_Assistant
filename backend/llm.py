
import requests

from config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
    OLLAMA_EMBEDDING_MODEL,
)


class OllamaError(RuntimeError):
    """
    Raised when communication with Ollama fails.
    """

    pass


def chat(
    messages: list[dict],
    temperature: float = 0.0,
    num_predict: int = 900,
) -> str:
    """
    Send a chat request to the locally running Ollama API.

    Supports multiple conversation messages, configurable
    temperature, and configurable response length.
    """

    url = (
        f"{OLLAMA_BASE_URL.rstrip('/')}"
        "/api/chat"
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,

        # Disable extended thinking for concise responses.
        "think": False,

        # Keep the model loaded between requests.
        "keep_alive": "10m",

        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=(10, OLLAMA_TIMEOUT),
        )

        response.raise_for_status()

        data = response.json()

        content = (
            data.get("message", {}).get("content", "")
        )

        if not isinstance(content, str) or not content.strip():
            raise OllamaError(
                "Ollama returned an empty or invalid response."
            )

        return content.strip()

    except requests.Timeout as exc:
        raise OllamaError(
            "\nOllama is running, but the model took too long "
            "to generate a response.\n\n"
            f"Ollama URL: {url}\n"
            f"Model: {OLLAMA_MODEL}\n"
            f"Read timeout: {OLLAMA_TIMEOUT} seconds\n\n"
            "Possible causes include a large database schema, "
            "a lengthy prompt, model loading, or slow CPU/GPU "
            "processing. Check OLLAMA_TIMEOUT in your .env file "
            "and consider reducing the prompt size."
        ) from exc

    except requests.ConnectionError as exc:
        raise OllamaError(
            "\nUnable to connect to Ollama.\n\n"
            f"Ollama URL: {url}\n"
            f"Model: {OLLAMA_MODEL}\n\n"
            "Make sure Ollama is running. You can check with "
            "'ollama list' or start the server with 'ollama serve'."
        ) from exc

    except requests.HTTPError as exc:
        raise OllamaError(
            "\nOllama returned an HTTP error.\n\n"
            f"Ollama URL: {url}\n"
            f"Model: {OLLAMA_MODEL}\n"
            f"HTTP status: {response.status_code}\n"
            f"Response: {response.text}"
        ) from exc

    except requests.RequestException as exc:
        raise OllamaError(
            f"Ollama HTTP request failed: {exc}"
        ) from exc

    except (ValueError, TypeError) as exc:
        raise OllamaError(
            f"Could not parse Ollama response: {exc}"
        ) from exc


def chat_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> str:
    """
    Convenience function for a single system prompt and user prompt.

    Used by SQL generation, response generation, and orchestration.
    """

    return chat(
        [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=temperature,
    )


def embed_text(text_value: str) -> list[float] | None:
    """
    Generate a text embedding using the configured Ollama
    embedding model.

    Returns None when the input is empty or embedding generation
    fails, allowing document search to use a lexical fallback.
    """

    if not text_value.strip():
        return None

    url = (
        f"{OLLAMA_BASE_URL.rstrip('/')}"
        "/api/embed"
    )

    try:
        response = requests.post(
            url,
            json={
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": text_value,
            },
            timeout=(10, OLLAMA_TIMEOUT),
        )

        response.raise_for_status()

        data = response.json()
        vectors = data.get("embeddings", [])

        if (
            not isinstance(vectors, list)
            or not vectors
            or not isinstance(vectors[0], list)
            or not vectors[0]
        ):
            return None

        return vectors[0]

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ):
        # Allow document retrieval to fall back to lexical search.
        return None
