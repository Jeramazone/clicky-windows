"""
Shared parsers for the two streaming wire formats Clicky's providers use:

  • Server-Sent Events with JSON payloads  (Gemini, GitHub Copilot)
  • newline-delimited JSON                 (Ollama chat + pull)

Both skip malformed lines instead of raising — a single bad chunk should
never abort an otherwise healthy stream.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

SSE_DATA_PREFIX = "data: "
SSE_DONE = "[DONE]"


async def iter_sse_json(response: httpx.Response) -> AsyncIterator[dict]:
    """Yield each decoded JSON object from an SSE response body."""
    async for line in response.aiter_lines():
        if not line.startswith(SSE_DATA_PREFIX):
            continue
        payload = line[len(SSE_DATA_PREFIX):].strip()
        if not payload or payload == SSE_DONE:
            continue
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


async def iter_ndjson(response: httpx.Response) -> AsyncIterator[dict]:
    """Yield each decoded JSON object from a newline-delimited JSON body."""
    async for line in response.aiter_lines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def dig(obj: Any, *keys: str, default: Any = None) -> Any:
    """Walk nested dicts safely: dig(chunk, "message", "content", default="")."""
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return default if cur is None else cur
