"""Reliable chat-completion client wrapping mock_llm.py with live-mode config switch."""

import os
import time
import warnings

import requests

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

CLIENT_STATS: dict[str, int | str | None] = {
    "rate_limit_retries": 0,
    "truncated_responses": 0,
    "last_finish_reason": None,
}


def reset_stats() -> None:
    """Reset tracked client retry and truncation counters."""
    CLIENT_STATS["rate_limit_retries"] = 0
    CLIENT_STATS["truncated_responses"] = 0
    CLIENT_STATS["last_finish_reason"] = None


def get_stats() -> dict[str, int | str | None]:
    """Return a snapshot of client call statistics."""
    return dict(CLIENT_STATS)


def _resolve_endpoint_and_key(
    url: str | None,
    api_key: str | None,
    model: str,
) -> tuple[bool, str, str | None, str]:
    """Resolve mock vs live mode configuration from environment variables."""
    is_live = os.getenv("LLM_MODE", "mock").strip().lower() == "live"
    if is_live:
        live_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY")
        if not live_key:
            raise RuntimeError(
                "LLM_MODE=live requires OPENROUTER_API_KEY or LLM_API_KEY in the environment."
            )
        target_url = url or os.getenv("LLM_BASE_URL", mock_llm.URL)
        target_model = os.getenv("LLM_MODEL", model)
        return True, target_url, live_key, target_model
    return False, (url or mock_llm.URL), api_key, model


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    *,
    url: str | None = None,
    api_key: str | None = "mock-key",
    model: str = "openai/gpt-4o-mini",
) -> str:
    """Send a chat completion request with exponential-backoff retry on HTTP 429 only."""
    is_live, target_url, resolved_key, target_model = _resolve_endpoint_and_key(url, api_key, model)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if resolved_key is not None:
        headers["Authorization"] = f"Bearer {resolved_key}"

    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        if is_live:
            resp = requests.post(target_url, headers=headers, json=payload, timeout=30)
        else:
            resp = mock_llm.post(target_url, headers=headers, json=payload)

        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            CLIENT_STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                CLIENT_STATS["truncated_responses"] = int(CLIENT_STATS["truncated_responses"] or 0) + 1
                warnings.warn("LLM response truncated with finish_reason='length'.", RuntimeWarning, stacklevel=2)
            return str(choice["message"]["content"])

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                CLIENT_STATS["rate_limit_retries"] = int(CLIENT_STATS["rate_limit_retries"] or 0) + 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"HTTP 429 Rate limit exceeded after {MAX_RETRIES} retries: {resp.text}")

        raise RuntimeError(f"LLM API error HTTP {resp.status_code}: {resp.text}")

    raise RuntimeError("Unreachable retry loop exit.")

