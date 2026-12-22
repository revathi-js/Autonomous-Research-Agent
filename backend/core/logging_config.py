"""Logging configuration with secret redaction."""

from __future__ import annotations

import logging
import logging.handlers
import re
from pathlib import Path

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),  # OpenAI-style keys
    re.compile(r"tvly-[A-Za-z0-9_\-]{10,}"),  # Tavily keys
    re.compile(r"(?i)(api[_-]?key|authorization|token|secret)(\s*[:=]\s*)([^\s,;'\"]+)"),
]


def redact(text: str) -> str:
    """Remove anything that looks like a credential from ``text``."""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 3:
            text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}***", text)
        else:
            text = pattern.sub("***REDACTED***", text)
    return text


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive
            return True
        record.msg = redact(message)
        record.args = None
        return True


_configured = False


def configure_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configure root logging once (console + optional rotating file)."""
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    root = logging.getLogger()
    root.setLevel(level.upper())

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.addFilter(RedactingFilter())
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        file_handler.addFilter(RedactingFilter())
        root.addHandler(file_handler)

    # Quiet noisy third-party loggers.
    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
