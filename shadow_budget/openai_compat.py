"""Minimal client for OpenAI-compatible chat-completions APIs (Groq, Gemini, ...).

Plain httpx, one endpoint. The 429 handling is explicit: honour Retry-After or the
"try again in Xs" hint, back off otherwise, and stop at once on a daily quota so
an eval run can end cleanly instead of sleeping for hours.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable

import httpx

from shadow_budget.config import ConfigError

DAILY_LIMIT_PATTERN = re.compile(r"per day|perday|\(RPD\)|\(TPD\)", re.IGNORECASE)
TRY_AGAIN_PATTERN = re.compile(r"try again in\s*((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.IGNORECASE)
MAX_WAIT_SECONDS = 120.0
MAX_BACKOFF_SECONDS = 60.0
SERVER_ERROR_STATUSES = (500, 502, 503, 504)
SERVER_ERROR_RETRIES = 2
# Request-level failures: httpx errors, URL problems and header-encoding errors. Anything
# else (e.g. a TypeError from a bad payload) is a programming error and propagates.
TRANSPORT_ERRORS = (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError, UnicodeError)


class OpenAICompatError(Exception):
    """A request failed. `status` is the HTTP status, or 0 for connection errors and timeouts."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(f"HTTP {status}: {message}" if status else message)


class RateLimitError(OpenAICompatError):
    """HTTP 429 persisted after every retry."""


class DailyLimitError(OpenAICompatError):
    """A daily quota (requests or tokens per day) is used up; retrying today will not help."""


def parse_try_again(message: str) -> float | None:
    """Seconds from a "try again in 1m2.5s" / "7.5s" / "450ms" hint, or None."""
    m = TRY_AGAIN_PATTERN.search(message)
    if not m:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(n) * scale[unit.lower()] for n, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1),
                                                                          re.IGNORECASE))


def backoff(attempt: int) -> float:
    """Exponential backoff for retry number `attempt` (0-based): 2, 4, 8, 16, 32, 60, 60, ..."""
    return min(2.0 ** (attempt + 1), MAX_BACKOFF_SECONDS)


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:  # an HTTP date; fall back to the message or backoff
        return None


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:1000] or resp.reason_phrase
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            msg = str(err["message"])
            code = err.get("code") or err.get("type")
            return f"{msg} ({code})" if code and str(code) not in msg else msg
        if isinstance(err, str):
            return err
    return resp.text[:1000]


def _clean_key(api_key: str) -> str:
    """Strip surrounding whitespace; reject keys that cannot go in an HTTP header (without echoing them)."""
    key = (api_key or "").strip()
    if not key:
        raise ConfigError("SB_OPENAI_API_KEY is empty.")
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in key):
        raise ConfigError("SB_OPENAI_API_KEY contains control or non-ASCII characters; "
                          "check for stray characters from copy and paste.")
    return key


def _transport_failure(exc: Exception, url: str) -> str:
    """A generic message for a failed request. Never str(exc): it can contain the request headers."""
    if isinstance(exc, httpx.TimeoutException):
        return f"Request to {url} timed out ({type(exc).__name__})"
    if isinstance(exc, httpx.ConnectError):
        return f"Could not connect to {url} ({type(exc).__name__})"
    return f"Request to {url} failed ({type(exc).__name__})"


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, *, timeout: float = 60, max_retries: int = 6,
                 transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = _clean_key(api_key)
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatClient({self.url!r})"

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***") if self._api_key else text

    def _error(self, cls: type[OpenAICompatError], status: int, message: str) -> OpenAICompatError:
        return cls(status, self._redact(message))

    def chat(self, payload: dict) -> dict:
        """POST payload to /chat/completions and return the decoded JSON response."""
        rate_retries = server_retries = 0
        while True:
            failure = None
            try:
                resp = self._http.post(self.url, json=payload,
                                       headers={"Authorization": f"Bearer {self._api_key}"})
            except TRANSPORT_ERRORS as e:  # these can quote the auth header, so their text is never used
                failure = _transport_failure(e, self.url)
            if failure is not None:  # raised outside the except block so the original is not chained
                raise OpenAICompatError(0, failure)

            if resp.is_success:
                try:
                    data = resp.json()
                except ValueError:
                    raise self._error(OpenAICompatError, resp.status_code, "response was not valid JSON") from None
                if not isinstance(data, dict):
                    raise self._error(OpenAICompatError, resp.status_code, "response was not a JSON object")
                return data

            message = _error_message(resp)
            if resp.status_code == 429:
                if DAILY_LIMIT_PATTERN.search(message):
                    raise self._error(DailyLimitError, 429, message)
                wait = _retry_after(resp)
                if wait is None:
                    wait = parse_try_again(message)
                if wait is None:
                    wait = backoff(rate_retries)
                if wait > MAX_WAIT_SECONDS:
                    raise self._error(DailyLimitError, 429, f"{message} (wait of {wait:.0f}s is too long)")
                if rate_retries >= self.max_retries:
                    raise self._error(RateLimitError, 429, f"{message} (gave up after {rate_retries} retries)")
                rate_retries += 1
                self._sleep(wait)
                continue

            if resp.status_code in SERVER_ERROR_STATUSES and server_retries < SERVER_ERROR_RETRIES:
                self._sleep(backoff(server_retries))
                server_retries += 1
                continue

            raise self._error(OpenAICompatError, resp.status_code, message)
