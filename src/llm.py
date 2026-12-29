"""Thin, readable LLM wrapper supporting Gemini, Groq, and Ollama.

Features:
- SQLite response cache so repeated eval runs spend 0 extra tokens.
- Exponential backoff retries for HTTP 429 / transient rate-limit errors.
- Consistent token count and latency reporting across providers.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import httpx

from config.settings import settings
from src.schemas import LLMResult


class MissingAPIKeyError(RuntimeError):
    """Raised when the selected cloud provider has no API key configured."""


class LLMCache:
    """Simple SQLite key-value cache for LLM responses."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.cache_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT,
                    model TEXT,
                    text TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    created_at REAL
                )
                """
            )

    @staticmethod
    def make_key(
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        payload = json.dumps(
            {
                "provider": provider,
                "model": model,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "json_mode": json_mode,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResult | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT provider, model, text, prompt_tokens, completion_tokens "
                "FROM responses WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return LLMResult(
            provider=row[0],
            model=row[1],
            text=row[2],
            prompt_tokens=row[3],
            completion_tokens=row[4],
            latency_ms=0.0,
            cached=True,
        )

    def set(self, key: str, result: LLMResult) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO responses
                (cache_key, provider, model, text, prompt_tokens, completion_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    result.provider,
                    result.model,
                    result.text,
                    result.prompt_tokens,
                    result.completion_tokens,
                    time.time(),
                ),
            )


_LAST_CALL_TS: dict[str, float] = {}


def _pace_provider(provider: str) -> None:
    """Sleep briefly between live calls so we stay under free-tier RPM caps."""
    if provider == "gemini":
        min_interval = settings.gemini_min_interval_seconds
    elif provider == "groq":
        min_interval = settings.groq_min_interval_seconds
    else:
        return
    if min_interval <= 0:
        return
    now = time.monotonic()
    last = _LAST_CALL_TS.get(provider)
    if last is not None:
        elapsed = now - last
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
    _LAST_CALL_TS[provider] = time.monotonic()


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    # Never spin-retry daily quota exhaustion (RPD/TPD) — fail fast so resumable runs stop cleanly.
    daily_signals = ("requests per day", "tokens per day", "(rpd)", "(tpd)")
    if any(signal in msg for signal in daily_signals):
        return False
    retry_signals = ("429", "resource_exhausted", "rate limit", "timeout", "503", "502", "500")
    return any(signal in msg for signal in retry_signals)


def _call_gemini(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> LLMResult:
    if not settings.gemini_api_key:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and paste your key from "
            "https://aistudio.google.com/apikey."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    config_kwargs: dict = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    usage = getattr(response, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

    return LLMResult(
        text=response.text or "",
        provider="gemini",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 2),
        cached=False,
    )


def _call_groq(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> LLMResult:
    if not settings.groq_api_key:
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and paste your key from "
            "https://console.groq.com/keys."
        )

    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    start = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    latency_ms = (time.perf_counter() - start) * 1000.0

    text = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

    return LLMResult(
        text=text,
        provider="groq",
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 2),
        cached=False,
    )


def _call_ollama(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> LLMResult:
    payload: dict = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_output_tokens,
        },
    }
    if json_mode:
        payload["format"] = "json"

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    start = time.perf_counter()
    resp = httpx.post(url, json=payload, timeout=120.0)
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - start) * 1000.0
    data = resp.json()

    return LLMResult(
        text=data.get("message", {}).get("content", ""),
        provider="ollama",
        model=model,
        prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
        completion_tokens=int(data.get("eval_count", 0) or 0),
        latency_ms=round(latency_ms, 2),
        cached=False,
    )


def generate_text(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    json_mode: bool = False,
    use_cache: bool = True,
    max_retries: int = 4,
    cache: LLMCache | None = None,
) -> LLMResult:
    """Call the configured LLM provider with caching and exponential backoff."""
    chosen_provider = (provider or settings.llm_provider).lower()
    if chosen_provider == "gemini":
        chosen_model = model or settings.gemini_model
        caller = _call_gemini
    elif chosen_provider == "groq":
        chosen_model = model or settings.groq_model
        caller = _call_groq
    elif chosen_provider == "ollama":
        chosen_model = model or settings.ollama_model
        caller = _call_ollama
    else:
        raise ValueError(f"Unsupported LLM provider: {chosen_provider!r}")

    temp = settings.temperature if temperature is None else temperature
    max_tok = settings.max_output_tokens if max_output_tokens is None else max_output_tokens

    llm_cache = cache or LLMCache()
    cache_key = llm_cache.make_key(
        chosen_provider, chosen_model, system_prompt, user_prompt, temp, json_mode
    )
    if use_cache:
        cached_result = llm_cache.get(cache_key)
        if cached_result is not None:
            return cached_result

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            _pace_provider(chosen_provider)
            result = caller(
                model=chosen_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temp,
                max_output_tokens=max_tok,
                json_mode=json_mode,
            )
            if use_cache:
                llm_cache.set(cache_key, result)
            return result
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            wait_seconds = min(60.0, 2.0 ** (attempt + 1))
            print(
                f"[llm] Retryable error from {chosen_provider}/{chosen_model} "
                f"(attempt {attempt + 1}/{max_retries}): {exc}. Waiting {wait_seconds:.0f}s..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError(f"LLM call failed after retries: {last_error}")
