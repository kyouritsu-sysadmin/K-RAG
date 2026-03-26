"""
Langfuse v4 tracing helpers.

Langfuse v4 uses OpenTelemetry for context propagation — no manual ContextVar
push/pop is needed.  The pattern throughout this codebase is:

1.  Each pipeline function is decorated with @observe(name="...", as_type="...").
    The decorator automatically creates a child span under the current OTEL context
    and ends it when the function returns.

2.  Inside each decorated function, lf.update_current_span() / update_current_generation()
    sets structured input / output / error metadata on the active span.

3.  app.py opens the root "rag-pipeline" agent span with start_as_current_observation()
    before calling graph.invoke(), so all node spans nest under it automatically.

4.  lf.flush() is called after every query to push events to Langfuse immediately.

If LANGFUSE_SECRET_KEY / LANGFUSE_PUBLIC_KEY are absent, or langfuse is not installed,
get_langfuse() returns None and observe() falls back to a no-op decorator — the
pipeline runs unchanged.
"""
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_SDK_AVAILABLE = False
_Langfuse_cls: Any = None
_observe_fn: Any = None

try:
    from langfuse import Langfuse as _Langfuse_cls, observe as _observe_fn  # type: ignore
    _SDK_AVAILABLE = True
except ImportError:
    logger.debug("langfuse package not installed — tracing disabled.")

_client: Any = None   # singleton Langfuse instance


def get_langfuse():
    """
    Returns the singleton Langfuse client (lazily initialised from env-vars),
    or None when credentials are absent or the SDK is unavailable.
    """
    global _client
    if _client is not None:
        return _client
    if not _SDK_AVAILABLE:
        return None
    if not (os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_PUBLIC_KEY")):
        return None
    try:
        _client = _Langfuse_cls()
        logger.info(
            "Langfuse tracing initialised (host=%s).",
            os.getenv("LANGFUSE_BASE_URL", "cloud.langfuse.com"),
        )
    except Exception as exc:
        logger.warning("Langfuse init failed (%s) — tracing disabled.", type(exc).__name__)
        _client = None
    return _client


# ---------------------------------------------------------------------------
# observe — re-exported with a no-op fallback when langfuse is unavailable
# ---------------------------------------------------------------------------

if _SDK_AVAILABLE:
    observe = _observe_fn
else:
    def observe(**kwargs):  # type: ignore[misc]
        """No-op decorator used when langfuse is not installed."""
        def decorator(func):
            return func
        return decorator
