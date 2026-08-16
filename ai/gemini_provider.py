"""
Google Gemini provider — uses the REST SSE streaming API directly (no extra deps).
Default model: gemini-2.5-flash (fast, cheap, vision-capable).
"""

from typing import AsyncIterator, List

import httpx

from ai.base_provider import BaseLLMProvider, Message
from ai.message_builder import gemini_contents
from config import cfg
from clicky_utils.http import endpoint_ok
from clicky_utils.streaming import iter_sse_json

DEFAULT_MODEL = "gemini-2.5-flash"
STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
)
MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiProvider(BaseLLMProvider):

    def __init__(self):
        self._api_key = cfg.google_api_key

    async def stream_response(
        self,
        user_text: str,
        screenshots_b64: List[str],
        history: List[Message],
        system_prompt: str,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        model = model or DEFAULT_MODEL

        body = {
            "contents": gemini_contents(user_text, screenshots_b64, history),
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.7},
        }

        url = f"{STREAM_URL.format(model=model)}?alt=sse&key={self._api_key}"

        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=body) as resp:
                resp.raise_for_status()
                async for obj in iter_sse_json(resp):
                    for cand in obj.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            text = part.get("text", "")
                            if text:
                                yield text

    async def health_check(self) -> bool:
        return await endpoint_ok(MODELS_URL, params={"key": self._api_key})
