import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def write_debug_json_log(log_dir: Path, filename: str, payload: dict) -> None:
    """Helper to write debug JSON logs commonly used across agent nodes."""
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / filename, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Could not write log to %s: %s", filename, type(exc).__name__)
