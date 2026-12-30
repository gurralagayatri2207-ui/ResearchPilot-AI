"""Explicit optional Langfuse spans, with metadata only and no raw questions."""
from contextlib import contextmanager
import os
import time
import logging

logger=logging.getLogger("researchpilot")
def enabled():
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_BASE_URL"))
@contextmanager
def span(name):
    manager=None
    observation=None
    if enabled():
        try:
            from langfuse import get_client
            manager=get_client().start_as_current_observation(as_type="span",name="researchpilot."+name)
            observation=manager.__enter__()
        except Exception:
            manager=None
            logger.warning("Langfuse unavailable; local telemetry retained")
    started=time.monotonic()
    try:
        yield observation
    finally:
        if manager:
            try:
                observation.update(output={"duration_ms":round((time.monotonic()-started)*1000,2)})
                manager.__exit__(None,None,None)
            except Exception:
                logger.warning("Langfuse export failed")
