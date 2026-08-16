"""Shared fixtures.

Clicky reads provider keys from the process environment and stores state under
%LOCALAPPDATA%\\Clicky. Both are isolated for every test so the suite never
touches a developer's real keys, caches or journal database.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_CLEARED_ENV = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DEEPGRAM_API_KEY",
    "ELEVENLABS_API_KEY",
    "ELEVENLABS_VOICE_ID",
    "TAVILY_API_KEY",
    "OLLAMA_HOST",
    "OLLAMA_MODEL",
    "OLLAMA_VISION_MODEL",
    "OLLAMA_TEXT_MODEL",
    "WHISPER_MODEL",
    "CLICKY_HOTKEY",
    "CLICKY_STT",
    "CLICKY_ACTIVE_LLM",
    "CLICKY_OLLAMA_VISION_MODEL",
    "CLICKY_OLLAMA_TEXT_MODEL",
)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Empty provider env + a throwaway app-data dir for each test."""
    for name in _CLEARED_ENV:
        monkeypatch.delenv(name, raising=False)
    appdata = tmp_path / "appdata"
    appdata.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(appdata))
    return appdata
