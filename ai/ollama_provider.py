from typing import AsyncIterator, List

import httpx

from ai.base_provider import BaseLLMProvider, Message
from ai.message_builder import ollama_messages
from ai.ollama_models_registry import is_vision_capable
from config import cfg
from clicky_utils.http import endpoint_ok
from clicky_utils.streaming import dig, iter_ndjson


class OllamaProvider(BaseLLMProvider):
    """
    Streams responses from a local Ollama instance.

    Auto-picks the right model per call:
        • Screenshots present → cfg.get_ollama_model("vision")
        • No screenshots      → cfg.get_ollama_model("text")

    A caller may still pass an explicit `model=` to override that choice
    (e.g. the panel's manual model dropdown).
    """

    def __init__(self):
        self._base = cfg.ollama_host.rstrip("/")
        # Kept for backward compat with old code paths reading self._model
        self._model = cfg.ollama_model

    def _pick_model(self, has_screenshots: bool) -> str:
        return cfg.get_ollama_model("vision" if has_screenshots else "text")

    async def stream_response(
        self,
        user_text: str,
        screenshots_b64: List[str],
        history: List[Message],
        system_prompt: str,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        # Resolution order:
        #   1. explicit `model=` arg (panel override)
        #   2. cfg vision/text slot based on attachment kind
        if model:
            chosen = model
        else:
            chosen = self._pick_model(bool(screenshots_b64))

        messages = ollama_messages(user_text, screenshots_b64, history, system_prompt)

        payload = {
            "model": chosen,
            "messages": messages,
            "stream": True,
            "options": {"num_predict": 1024},
        }

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self._base}/api/chat",
                json=payload,
            ) as response:
                if response.status_code == 404:
                    # Surface a useful error when the chosen model isn't
                    # installed locally — students hit this constantly.
                    raise RuntimeError(
                        f"Ollama doesn't have '{chosen}' installed. "
                        f"Run `ollama pull {chosen}` or pick another model "
                        f"from Tray → Ollama."
                    )
                response.raise_for_status()
                async for data in iter_ndjson(response):
                    chunk = dig(data, "message", "content", default="")
                    if chunk:
                        yield chunk
                    if data.get("done"):
                        break

    async def health_check(self) -> bool:
        return await endpoint_ok(f"{self._base}/api/tags")

    async def list_models(self) -> List[str]:
        """Return all installed model names (flat list)."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self._base}/api/tags")
                data = r.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []

    async def list_models_classified(self) -> dict[str, list[str]]:
        """Installed models split into {'vision': [...], 'text': [...]}.

        Heuristic-based — see ollama_models_registry.is_vision_capable().
        """
        names = await self.list_models()
        out: dict[str, list[str]] = {"vision": [], "text": []}
        for n in names:
            if is_vision_capable(n):
                out["vision"].append(n)
            else:
                out["text"].append(n)
        out["vision"].sort()
        out["text"].sort()
        return out
