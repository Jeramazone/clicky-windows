import pytest

from config import Config


@pytest.fixture
def make_cfg(monkeypatch):
    def _make(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return Config()

    return _make


class TestKeyLoading:
    def test_missing_keys_are_none(self, make_cfg):
        cfg = make_cfg()
        assert cfg.anthropic_api_key is None
        assert cfg.openai_api_key is None
        assert cfg.google_api_key is None
        assert cfg.deepgram_api_key is None
        assert cfg.tavily_api_key is None

    def test_empty_string_key_is_normalised_to_none(self, make_cfg):
        assert make_cfg(ANTHROPIC_API_KEY="").anthropic_api_key is None

    def test_google_key_falls_back_to_gemini_key(self, make_cfg):
        assert make_cfg(GEMINI_API_KEY="g-key").google_api_key == "g-key"

    def test_google_key_wins_over_gemini_key(self, make_cfg):
        cfg = make_cfg(GOOGLE_API_KEY="google", GEMINI_API_KEY="gemini")
        assert cfg.google_api_key == "google"

    def test_defaults(self, make_cfg):
        cfg = make_cfg()
        assert cfg.ollama_host == "http://localhost:11434"
        assert cfg.ollama_model == "llama3.2-vision"
        assert cfg.whisper_model == "base"
        assert cfg.hotkey == "ctrl+alt+space"

    def test_hotkey_override(self, make_cfg):
        assert make_cfg(CLICKY_HOTKEY="ctrl+shift+k").hotkey == "ctrl+shift+k"


class TestLlmProvider:
    def test_priority_chain(self, make_cfg):
        assert make_cfg(ANTHROPIC_API_KEY="a", OPENAI_API_KEY="o",
                        GOOGLE_API_KEY="g").llm_provider() == "claude"

    def test_openai_when_no_claude_key(self, make_cfg):
        assert make_cfg(OPENAI_API_KEY="o", GOOGLE_API_KEY="g").llm_provider() == "openai"

    def test_gemini_when_only_google_key(self, make_cfg):
        assert make_cfg(GOOGLE_API_KEY="g").llm_provider() == "gemini"

    def test_ollama_is_the_final_fallback(self, make_cfg):
        assert make_cfg().llm_provider() == "ollama"

    def test_runtime_override_wins(self, make_cfg):
        cfg = make_cfg(ANTHROPIC_API_KEY="a", OPENAI_API_KEY="o")
        cfg.set_active_llm("OpenAI")
        assert cfg.llm_provider() == "openai"

    def test_override_to_unavailable_provider_is_ignored(self, make_cfg):
        cfg = make_cfg(ANTHROPIC_API_KEY="a")
        cfg.set_active_llm("gemini")
        assert cfg.llm_provider() == "claude"


class TestAvailableProviders:
    def test_only_ollama_without_keys(self, make_cfg):
        assert make_cfg().available_llm_providers() == ["ollama"]

    def test_lists_every_configured_provider_in_priority_order(self, make_cfg):
        cfg = make_cfg(ANTHROPIC_API_KEY="a", OPENAI_API_KEY="o", GOOGLE_API_KEY="g")
        assert cfg.available_llm_providers() == ["claude", "openai", "gemini", "ollama"]


class TestSttProvider:
    def test_deepgram_wins(self, make_cfg):
        assert make_cfg(DEEPGRAM_API_KEY="d", OPENAI_API_KEY="o").stt_provider() == "deepgram"

    def test_openai_second(self, make_cfg):
        assert make_cfg(OPENAI_API_KEY="o").stt_provider() == "openai"

    def test_local_fallback(self, make_cfg):
        assert make_cfg().stt_provider() in ("whisper_cpp", "faster_whisper")

    def test_forced_override(self, make_cfg):
        cfg = make_cfg(CLICKY_STT="whisper_cpp", DEEPGRAM_API_KEY="d")
        assert cfg.stt_provider() == "whisper_cpp"

    def test_unknown_override_is_ignored(self, make_cfg):
        cfg = make_cfg(CLICKY_STT="nonsense", DEEPGRAM_API_KEY="d")
        assert cfg.stt_provider() == "deepgram"


class TestTtsAndSearchProviders:
    def test_elevenlabs_wins(self, make_cfg):
        assert make_cfg(ELEVENLABS_API_KEY="e", OPENAI_API_KEY="o").tts_provider() == "elevenlabs"

    def test_openai_tts(self, make_cfg):
        assert make_cfg(OPENAI_API_KEY="o").tts_provider() == "openai"

    def test_edge_tts_fallback(self, make_cfg):
        assert make_cfg().tts_provider() == "edge_tts"

    def test_tavily_when_key_present(self, make_cfg):
        assert make_cfg(TAVILY_API_KEY="t").search_provider() == "tavily"

    def test_duckduckgo_fallback(self, make_cfg):
        assert make_cfg().search_provider() == "duckduckgo"


class TestOllamaModelSlots:
    def test_vision_slot_defaults_to_legacy_knob(self, make_cfg):
        cfg = make_cfg(OLLAMA_MODEL="llava:7b")
        assert cfg.get_ollama_model("vision") == "llava:7b"

    def test_text_slot_has_its_own_default(self, make_cfg):
        assert make_cfg(OLLAMA_MODEL="llava:7b").get_ollama_model("text") == "llama3.2:3b"

    def test_explicit_slot_env_wins_over_legacy_knob(self, make_cfg):
        cfg = make_cfg(OLLAMA_MODEL="llava:7b", OLLAMA_VISION_MODEL="qwen2-vl:7b",
                       OLLAMA_TEXT_MODEL="mistral:7b")
        assert cfg.get_ollama_model("vision") == "qwen2-vl:7b"
        assert cfg.get_ollama_model("text") == "mistral:7b"

    def test_runtime_switch(self, make_cfg):
        cfg = make_cfg()
        cfg.set_ollama_model("vision", "minicpm-v")
        cfg.set_ollama_model("text", "phi3.5")
        assert cfg.get_ollama_model("vision") == "minicpm-v"
        assert cfg.get_ollama_model("text") == "phi3.5"
        assert cfg.ollama_vision_model == "minicpm-v"
        assert cfg.ollama_text_model == "phi3.5"

    def test_unknown_slot_is_a_no_op(self, make_cfg):
        cfg = make_cfg()
        before = cfg.get_ollama_model("vision")
        cfg.set_ollama_model("audio", "whatever")
        assert cfg.get_ollama_model("vision") == before

    def test_default_kind_is_vision(self, make_cfg):
        cfg = make_cfg(OLLAMA_VISION_MODEL="qwen2-vl:7b")
        assert cfg.get_ollama_model() == "qwen2-vl:7b"


class TestDescribe:
    def test_reports_active_providers_and_models(self, make_cfg):
        cfg = make_cfg(ANTHROPIC_API_KEY="a", TAVILY_API_KEY="t",
                       OLLAMA_VISION_MODEL="qwen2-vl:7b")
        described = cfg.describe()
        assert described["llm"] == "claude"
        assert described["search"] == "tavily"
        assert described["tts"] == "edge_tts"
        assert described["ollama_vision_model"] == "qwen2-vl:7b"
        assert described["ollama_text_model"] == "llama3.2:3b"

    def test_reflects_runtime_model_switch(self, make_cfg):
        cfg = make_cfg()
        cfg.set_ollama_model("text", "mistral:7b")
        assert cfg.describe()["ollama_text_model"] == "mistral:7b"
