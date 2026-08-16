"""
Builders for the chat payload shapes Clicky's providers send.

Three wire formats are covered:
  • OpenAI-style   — OpenAI, GitHub Copilot (image_url data-URI parts)
  • Anthropic      — Claude (base64 image source blocks, system sent separately)
  • Ollama         — images as a flat list of base64 strings on the user message
"""

from __future__ import annotations

from typing import List, Optional

from ai.base_provider import Message

JPEG_MIME = "image/jpeg"


def history_messages(history: List[Message]) -> list[dict]:
    """Conversation history as plain {role, content} dicts."""
    return [{"role": msg.role, "content": msg.content} for msg in history]


def openai_messages(
    user_text: str,
    screenshots_b64: List[str],
    history: List[Message],
    system_prompt: str,
    image_detail: Optional[str] = None,
    plain_text_without_images: bool = False,
) -> list[dict]:
    """OpenAI-compatible messages, screenshots inlined as data-URI image parts.

    image_detail            — optional OpenAI `detail` hint (e.g. "high").
    plain_text_without_images — send the user turn as a bare string when there
                                are no screenshots (some endpoints reject
                                single-part content arrays).
    """
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    messages.extend(history_messages(history))

    if plain_text_without_images and not screenshots_b64:
        messages.append({"role": "user", "content": user_text})
        return messages

    content: list = []
    for img_b64 in screenshots_b64:
        image_url: dict = {"url": f"data:{JPEG_MIME};base64,{img_b64}"}
        if image_detail:
            image_url["detail"] = image_detail
        content.append({"type": "image_url", "image_url": image_url})
    content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": content})
    return messages


def anthropic_messages(
    user_text: str,
    screenshots_b64: List[str],
    history: List[Message],
) -> list[dict]:
    """Anthropic messages. The system prompt is a separate API argument."""
    messages = history_messages(history)

    content: list = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": JPEG_MIME, "data": img_b64},
        }
        for img_b64 in screenshots_b64
    ]
    content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": content})
    return messages


def gemini_contents(
    user_text: str,
    screenshots_b64: List[str],
    history: List[Message],
) -> list[dict]:
    """Gemini `contents` list — assistant turns are labelled "model"."""
    contents = [
        {
            "role": "user" if msg.role == "user" else "model",
            "parts": [{"text": msg.content}],
        }
        for msg in history
    ]

    parts: list = [
        {"inline_data": {"mime_type": JPEG_MIME, "data": img_b64}}
        for img_b64 in screenshots_b64
    ]
    parts.append({"text": user_text})
    contents.append({"role": "user", "parts": parts})
    return contents


def ollama_messages(
    user_text: str,
    screenshots_b64: List[str],
    history: List[Message],
    system_prompt: str,
) -> list[dict]:
    """Ollama messages — screenshots ride along as an `images` list."""
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    messages.extend(history_messages(history))

    user_msg: dict = {"role": "user", "content": user_text}
    if screenshots_b64:
        user_msg["images"] = screenshots_b64
    messages.append(user_msg)
    return messages
