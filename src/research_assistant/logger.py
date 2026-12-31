"""Structured console logging and JSONL trace writing with secret redaction."""

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from research_assistant.schemas import QueryTrace

PACKAGE_LOGGER_NAME = "research_assistant"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
OPENROUTER_KEY_PATTERN = re.compile(r"sk-or-v1-[A-Za-z0-9_-]+")
REDACTED_PLACEHOLDER = "[REDACTED]"


def _normalize_secrets(secrets: Sequence[str]) -> tuple[str, ...]:
    unique_secrets = {secret.strip() for secret in secrets if secret and secret.strip()}
    return tuple(sorted(unique_secrets, key=len, reverse=True))


def redact_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Replace registered secrets and OpenRouter key patterns with `[REDACTED]`."""
    redacted = text
    for secret in _normalize_secrets(secrets):
        redacted = redacted.replace(secret, REDACTED_PLACEHOLDER)
    return OPENROUTER_KEY_PATTERN.sub(REDACTED_PLACEHOLDER, redacted)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks registered secrets and OpenRouter keys."""

    def __init__(self, secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._secrets = _normalize_secrets(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            formatted = record.getMessage()
        except Exception:
            formatted = str(record.msg)
        record.msg = redact_text(formatted, self._secrets)
        record.args = None
        return True


def write_trace(
    trace: "QueryTrace",
    trace_path: Path | str,
    secrets: Sequence[str] = (),
) -> None:
    """Append one redacted JSONL execution trace record to `trace_path`."""
    destination = Path(trace_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = redact_text(trace.model_dump_json(), secrets=secrets)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(f"{serialized}\n")


def configure_logging(level: str = "INFO", secrets: Sequence[str] = ()) -> logging.Logger:
    """Configure the package logger without adding duplicate handlers on repeat calls."""
    normalized_level = level.strip().upper()
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(getattr(logging, normalized_level, logging.INFO))

    logger.handlers.clear()
    logger.filters.clear()

    redacting_filter = SecretRedactingFilter(secrets=secrets)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    handler.addFilter(redacting_filter)

    # Attach to both logger and handler so child loggers are redacted before propagation.
    logger.addFilter(redacting_filter)
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped under the `research_assistant` namespace."""
    if name == PACKAGE_LOGGER_NAME or name.startswith(f"{PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")
