
import re
import logging
import time
import random
import threading
import requests

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import xml.etree.ElementTree as ET


logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = (10, 40)

USER_AGENT = "SymbioVectorAcademicResearch/1.0"

MAX_RETRIES = 3

RETRYABLE_STATUS_CODES = {
    429,
    500,
    502,
    503,
    504,
}

# One reusable session per thread.
# This avoids sharing mutable requests.Session objects
# across concurrent worker threads.
_thread_local = threading.local()


class AcademicProviderError(RuntimeError):
    """Base exception for academic provider errors."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)

        self.status_code = status_code
        self.retryable = retryable


class ProviderNotConfiguredError(AcademicProviderError):
    """Raised when a provider lacks required configuration."""


def clean_text(value: Any) -> str:
    """Clean and normalise text."""

    if value is None:
        return ""

    if isinstance(value, list):
        value = " ".join(str(item) for item in value)

    return re.sub(r"\s+", " ", str(value)).strip()


def make_session() -> requests.Session:
    """Return a reusable HTTP session for the current thread."""

    session = getattr(_thread_local, "session", None)

    if session is None:
        session = requests.Session()

        session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })

        _thread_local.session = session

    return session


def _retry_delay(response, attempt: int) -> float:
    """
    Calculate retry delay.

    Respect Retry-After when supplied by the server.
    Otherwise use exponential backoff with jitter.
    """

    retry_after = (
        response.headers.get("Retry-After")
        if response is not None
        else None
    )

    if retry_after:

        try:
            return max(0.0, float(retry_after))

        except (ValueError, TypeError):

            try:
                retry_date = parsedate_to_datetime(
                    retry_after
                )

                if retry_date.tzinfo is None:
                    retry_date = retry_date.replace(
                        tzinfo=timezone.utc
                    )

                seconds = (
                    retry_date - datetime.now(timezone.utc)
                ).total_seconds()

                return max(0.0, seconds)

            except (
                TypeError,
                ValueError,
                OverflowError,
            ):
                logger.warning(
                    "Could not parse Retry-After header: %s",
                    retry_after,
                )

    return min(
        (2 ** attempt) + random.uniform(0, 0.5),
        30.0,
    )


def _request_with_retry(
    method: str,
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: tuple = DEFAULT_TIMEOUT,
    json_body: dict | None = None,
) -> requests.Response:
    """Execute an HTTP request with consistent retry handling."""

    session = make_session()

    for attempt in range(MAX_RETRIES + 1):

        response = None

        try:
            response = session.request(
                method=method,
                url=url,
                params=params,
                headers=headers,
                json=json_body,
                timeout=timeout,
            )

            if response.status_code in RETRYABLE_STATUS_CODES:

                if attempt < MAX_RETRIES:

                    delay = _retry_delay(
                        response,
                        attempt,
                    )

                    logger.warning(
                        "HTTP %s from %s. "
                        "Retrying in %.2f seconds "
                        "(attempt %s/%s).",
                        response.status_code,
                        url,
                        delay,
                        attempt + 1,
                        MAX_RETRIES,
                    )

                    response.close()
                    time.sleep(delay)
                    continue

                status = response.status_code

                raise AcademicProviderError(
                    f"HTTP {status} returned by {url} "
                    f"after {MAX_RETRIES} retries.",
                    status_code=status,
                    retryable=True,
                )

            response.raise_for_status()

            return response

        except requests.Timeout as exc:

            if response is not None:
                response.close()

            if attempt < MAX_RETRIES:

                delay = min(
                    (2 ** attempt) + random.uniform(0, 0.5),
                    30.0,
                )

                logger.warning(
                    "Request timed out. Retrying in "
                    "%.2f seconds: %s",
                    delay,
                    url,
                )

                time.sleep(delay)
                continue

            raise AcademicProviderError(
                f"Request timed out after retries: {url}",
                retryable=True,
            ) from exc

        except requests.ConnectionError as exc:

            if response is not None:
                response.close()

            if attempt < MAX_RETRIES:

                delay = min(
                    (2 ** attempt) + random.uniform(0, 0.5),
                    30.0,
                )

                logger.warning(
                    "Connection failed. Retrying in "
                    "%.2f seconds: %s",
                    delay,
                    url,
                )

                time.sleep(delay)
                continue

            raise AcademicProviderError(
                f"Connection failed after retries "
                f"for {url}: {exc}",
                retryable=True,
            ) from exc

        except requests.HTTPError as exc:

            status = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            if response is not None:
                response.close()

            raise AcademicProviderError(
                f"HTTP {status or 'unknown'} returned by {url}",
                status_code=status,
                retryable=False,
            ) from exc

        except requests.RequestException as exc:

            if response is not None:
                response.close()

            raise AcademicProviderError(
                f"Request failed for {url}: {exc}"
            ) from exc

    raise AcademicProviderError(
        f"Request failed after retries: {url}"
    )


def request_json(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: tuple = DEFAULT_TIMEOUT,
    method: str = "GET",
    json_body: dict | None = None,
) -> dict:
    """Send an HTTP request and return JSON."""

    response = _request_with_retry(
        method=method,
        url=url,
        params=params,
        headers=headers,
        timeout=timeout,
        json_body=json_body,
    )

    try:
        try:
            return response.json()

        except ValueError as exc:

            raise AcademicProviderError(
                f"Invalid JSON returned by {url}"
            ) from exc

    finally:
        response.close()


def request_xml(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: tuple = DEFAULT_TIMEOUT,
):
    """Retrieve and parse XML with the same retry policy."""

    request_headers = {
        "Accept": "application/xml, text/xml",
    }

    if headers:
        request_headers.update(headers)

    response = _request_with_retry(
        method="GET",
        url=url,
        params=params,
        headers=request_headers,
        timeout=timeout,
    )

    try:
        try:
            return ET.fromstring(response.content)

        except ET.ParseError as exc:

            raise AcademicProviderError(
                f"Invalid XML returned by {url}"
            ) from exc

    finally:
        response.close()


def empty_publication(
    provider: str,
    title: str = "",
) -> dict:
    """Return the standard publication structure."""

    return {
        "source_database": provider,
        "source_id": "",
        "title": clean_text(title),
        "authors": [],
        "publication_year": None,
        "publication_date": "",
        "journal": "",
        "abstract": "",
        "doi": "",
        "url": "",
        "open_access": None,
        "cited_by_count": None,
        "type": "",
    }


def normalise_doi(value: str) -> str:
    """Normalise DOI values and remove DOI URL prefixes."""

    doi = clean_text(value)

    if not doi:
        return ""

    doi = re.sub(
        r"^(?:https?://)?(?:dx\.)?doi\.org/",
        "",
        doi,
        flags=re.IGNORECASE,
    )

    doi = re.sub(
        r"^doi:\s*",
        "",
        doi,
        flags=re.IGNORECASE,
    )

    return doi.strip().rstrip(".,;)")


def doi_url(value: str) -> str:
    """Convert a DOI into a resolvable URL."""

    doi = normalise_doi(value)

    if not doi:
        return ""

    return f"https://doi.org/{doi}"


def safe_int(value):
    """Safely convert a value to an integer."""

    try:
        if value is None or value == "":
            return None

        return int(value)

    except (TypeError, ValueError, OverflowError):
        return None
