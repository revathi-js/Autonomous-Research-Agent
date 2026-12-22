"""Generic helper functions."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is all zeros)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def truncate(text: str, limit: int = 300, suffix: str = "…") -> str:
    text = text or ""
    return text if len(text) <= limit else text[: max(0, limit - len(suffix))].rstrip() + suffix


def slugify(text: str, max_length: int = 60) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return slug[:max_length] or "item"


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager measuring elapsed seconds into ``result['elapsed']``."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - start


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse JSON from an LLM response that may contain fences or surrounding prose.

    Raises ``ValueError`` if no valid JSON object/array can be found.
    """
    if text is None:
        raise ValueError("Empty response")
    candidates: list[str] = [text.strip()]
    candidates += [m.group(1).strip() for m in _JSON_FENCE.finditer(text)]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            pass
    # Fallback: scan for the first balanced JSON object/array.
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char in "{[":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON found in model response")


def as_str_list(value: Any, limit: int | None = None) -> list[str]:
    """Coerce an LLM-provided value into a clean list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    items = [str(v).strip() for v in value if v is not None and str(v).strip()]
    return items[:limit] if limit else items
