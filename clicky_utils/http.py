"""HTTP reachability probes shared by provider health checks."""

from __future__ import annotations

from typing import Optional

import httpx


async def endpoint_ok(
    url: str,
    timeout: float = 5.0,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
) -> bool:
    """True if a GET to `url` answers 200. Never raises."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url, params=params, headers=headers)
            return r.status_code == 200
    except Exception:
        return False


def endpoint_ok_sync(
    url: str,
    timeout: float = 5.0,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
) -> bool:
    """Blocking variant of `endpoint_ok`, safe to call from any thread."""
    try:
        r = httpx.get(url, params=params, headers=headers, timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False
