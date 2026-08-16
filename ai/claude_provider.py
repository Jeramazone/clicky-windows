from typing import AsyncIterator, List

import anthropic

from ai.base_provider import BaseLLMProvider, Message
from ai.message_builder import anthropic_messages
from config import cfg

DEFAULT_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024


class ClaudeProvider(BaseLLMProvider):

    def __init__(self):
        self._client = anthropic.AsyncAnthropic(api_key=cfg.anthropic_api_key)

    async def stream_response(
        self,
        user_text: str,
        screenshots_b64: List[str],
        history: List[Message],
        system_prompt: str,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        model = model or DEFAULT_MODEL

        messages = anthropic_messages(user_text, screenshots_b64, history)

        async with self._client.messages.stream(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=messages,
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def health_check(self) -> bool:
        try:
            await self._client.models.list()
            return True
        except Exception:
            return False
