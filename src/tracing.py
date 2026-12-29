"""Non-blocking Langfuse v5 tracing wrapper (Phase 4).

Design rule:
- Tracing failures (missing keys, network timeouts, SDK errors) must NEVER
  break the RAG chatbot or evaluation runs.
- Uses Langfuse v5 `get_client()` + `start_as_current_observation(...)`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

from config.settings import settings


class _NoOpObservation:
    """Safe placeholder returned when Langfuse is disabled or fails."""

    def update(self, **kwargs: Any) -> None:
        return None


_CLIENT: Any | None = None
_CLIENT_INIT_FAILED = False


def get_langfuse_client() -> Any | None:
    """Return a configured Langfuse client, or None if disabled/unavailable."""
    global _CLIENT, _CLIENT_INIT_FAILED
    if _CLIENT_INIT_FAILED:
        return None
    if _CLIENT is not None:
        return _CLIENT

    pub = settings.langfuse_public_key
    sec = settings.langfuse_secret_key
    if not pub or not sec:
        return None

    try:
        # Langfuse v5 reads LANGFUSE_BASE_URL (keep LANGFUSE_HOST fallback for compatibility)
        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", pub)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", sec)
        os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_host)
        from langfuse import get_client

        _CLIENT = get_client()
        return _CLIENT
    except Exception:
        _CLIENT_INIT_FAILED = True
        return None


@contextmanager
def trace_observation(
    name: str,
    as_type: str = "span",
    *,
    input_data: Any = None,
    model: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Wrap any pipeline step in a Langfuse observation; never raises on trace error."""
    client = get_langfuse_client()
    if client is None:
        yield _NoOpObservation()
        return

    cm = None
    obs = None
    try:
        kwargs: dict[str, Any] = {"as_type": as_type, "name": name}
        if input_data is not None:
            kwargs["input"] = input_data
        if model is not None:
            kwargs["model"] = model
        if metadata is not None:
            kwargs["metadata"] = metadata
        cm = client.start_as_current_observation(**kwargs)
        obs = cm.__enter__()
    except Exception:
        yield _NoOpObservation()
        return

    try:
        yield obs
    finally:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass


def safe_update(obs: Any, **kwargs: Any) -> None:
    """Safely update an observation without ever raising."""
    try:
        obs.update(**kwargs)
    except Exception:
        pass


def flush_traces() -> None:
    """Flush buffered telemetry at process end; errors are ignored."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        pass
