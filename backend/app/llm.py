"""Provider-neutral, TEXT-ONLY language-model client for the board reviewers (app/board_review.py).

Only text goes out: the evidence packet built by board_review (scores, labels, flags, validation wording). No image, no filename, no patient data.
The wire format is the widely implemented chat-completions protocol (many hosted providers and self-hosted servers speak it), so the provider is a
configuration choice (CHEST_LLM_URL / _TOKEN / _MODEL), not code. Reuses the standard-library transport of the report module.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

from .config import Settings
from .report import ReportError, _content, http_post


class LlmError(Exception):
    """Transport, HTTP or response-shape failure (never a content-validation failure: that is board_review's job)."""


class LlmClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


class ChatCompletionsClient:
    # Waits (seconds) before retrying a rate-limited call. Free tiers limit requests/tokens per minute and a case makes up to 3 calls in a row,
    # so one short, bounded wait usually clears it; after the last wait the 429 is reported as before. Only HTTP 429 is retried.
    RATE_LIMIT_WAITS = (4.0, 10.0)

    def __init__(self, url: str, token: str, model: str, timeout: float,
                 post: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] = http_post,
                 max_tokens: int = 900, temperature: float = 0.2, sleep: Callable[[float], None] = time.sleep):
        self.url, self.model, self.timeout, self.post, self.sleep = url, model, timeout, post, sleep
        self.max_tokens, self.temperature = max_tokens, temperature
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}

    def complete(self, system: str, user: str) -> str:
        payload = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        waits = iter(self.RATE_LIMIT_WAITS)
        while True:
            try:
                return _content(self.post(self.url, self._headers, payload, self.timeout))
            except ReportError as e:      # http_post / _content raise this for transport, HTTP and shape problems
                wait = next(waits, None) if "HTTP 429" in str(e) else None
                if wait is None:
                    raise LlmError(str(e)) from None
                self.sleep(wait)


def build_llm(settings: Settings) -> ChatCompletionsClient | None:
    """None when no provider is configured. Fails fast on a bad configuration (never silently downgrades to http for a remote host)."""
    if not settings.llm_url:
        return None
    u = urlparse(settings.llm_url)
    local = u.hostname in ("localhost", "127.0.0.1", "::1")
    if u.scheme != "https" and not (u.scheme == "http" and local):
        raise ValueError("CHEST_LLM_URL must be an https URL (plain http only for localhost)")
    if not settings.llm_model:
        raise ValueError("CHEST_LLM_MODEL is required when CHEST_LLM_URL is set")
    if not settings.llm_token and not local:
        raise ValueError("CHEST_LLM_TOKEN is required for a remote provider")
    return ChatCompletionsClient(settings.llm_url, settings.llm_token, settings.llm_model, settings.llm_timeout, max_tokens=settings.llm_max_tokens)
