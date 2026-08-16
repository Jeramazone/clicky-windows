"""
Tiny JSON-on-disk cache with a `fetched_at` timestamp and TTL check.

Used by the model registries, which all follow the same shape:

    {"fetched_at": <unix seconds>, "models": [...]}
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def read_blob(path: Path) -> dict:
    """Return the cache contents, or an empty dict if missing / unreadable."""
    if not path.exists():
        return {}
    try:
        blob = json.loads(path.read_text())
    except Exception:
        return {}
    return blob if isinstance(blob, dict) else {}


def read_value(path: Path, key: str, default: Any = None) -> Any:
    """Read one key out of the cache, falling back to `default`."""
    value = read_blob(path).get(key)
    return default if value is None else value


def write_value(path: Path, key: str, value: Any) -> None:
    """Write `{key: value}` plus the current timestamp to the cache file."""
    path.write_text(json.dumps({"fetched_at": time.time(), key: value}, indent=2))


def is_stale(path: Path, ttl_seconds: float) -> bool:
    """True if the cache is missing, unreadable, or older than `ttl_seconds`."""
    if not path.exists():
        return True
    blob = read_blob(path)
    if not blob:
        return True
    try:
        fetched_at = float(blob.get("fetched_at", 0))
    except (TypeError, ValueError):
        return True
    return (time.time() - fetched_at) > ttl_seconds
