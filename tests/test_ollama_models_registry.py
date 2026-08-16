import asyncio
import json

import httpx
import pytest

from ai import ollama_models_registry as reg


class TestRecommendations:
    def test_vision_recs_are_tagged_vision(self):
        assert reg.RECOMMENDED_VISION
        assert all(r.use_for == "vision" for r in reg.RECOMMENDED_VISION)

    def test_text_recs_are_tagged_text(self):
        assert reg.RECOMMENDED_TEXT
        assert all(r.use_for == "text" for r in reg.RECOMMENDED_TEXT)

    def test_every_rec_is_fully_populated(self):
        for rec in (*reg.RECOMMENDED_VISION, *reg.RECOMMENDED_TEXT):
            assert rec.name and rec.label and rec.size and rec.blurb

    def test_pull_tags_are_unique(self):
        names = [r.name for r in (*reg.RECOMMENDED_VISION, *reg.RECOMMENDED_TEXT)]
        assert len(names) == len(set(names))

    def test_recs_are_immutable(self):
        with pytest.raises(Exception):
            reg.RECOMMENDED_VISION[0].name = "other"

    def test_recommended_vision_models_pass_the_vision_heuristic(self):
        assert all(reg.is_vision_capable(r.name) for r in reg.RECOMMENDED_VISION)


class TestIsVisionCapable:
    @pytest.mark.parametrize(
        "name",
        ["llama3.2-vision:11b", "qwen2-vl:7b", "llava:7b", "bakllava", "minicpm-v",
         "moondream", "cogvlm", "internvl", "gemma3:4b", "pixtral", "QWEN2-VL:7B"],
    )
    def test_vision_models(self, name):
        assert reg.is_vision_capable(name) is True

    @pytest.mark.parametrize(
        "name", ["llama3.2:3b", "mistral:7b", "phi3.5", "qwen2.5-coder:7b", "gemma2:9b"],
    )
    def test_text_only_models(self, name):
        assert reg.is_vision_capable(name) is False

    @pytest.mark.parametrize("name", ["", None])
    def test_empty_input(self, name):
        assert reg.is_vision_capable(name) is False


class _FakeStream:
    def __init__(self, status_code, lines):
        self.status_code = status_code
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeClient:
    def __init__(self, response, recorder):
        self._response = response
        self._recorder = recorder

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    def stream(self, method, url, json=None):
        self._recorder.update(method=method, url=url, json=json)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


@pytest.fixture
def fake_httpx(monkeypatch):
    recorder = {}

    def _install(response):
        monkeypatch.setattr(
            httpx, "AsyncClient",
            lambda *a, **k: _FakeClient(response, recorder),
        )
        return recorder

    return _install


class TestPullModel:
    def test_success_reports_progress(self, fake_httpx):
        lines = [
            json.dumps({"status": "pulling manifest"}),
            "",
            "not json",
            json.dumps({"status": "success"}),
        ]
        recorder = fake_httpx(_FakeStream(200, lines))
        seen = []

        ok = asyncio.run(
            reg.pull_model("llava:7b", "http://localhost:11434/", on_progress=seen.append)
        )

        assert ok is True
        assert seen == ["pulling manifest", "success"]
        assert recorder["url"] == "http://localhost:11434/api/pull"
        assert recorder["json"] == {"name": "llava:7b", "stream": True}

    def test_http_error_returns_false(self, fake_httpx):
        fake_httpx(_FakeStream(404, []))
        assert asyncio.run(reg.pull_model("nope", "http://localhost:11434")) is False

    def test_error_line_returns_false(self, fake_httpx):
        fake_httpx(_FakeStream(200, [json.dumps({"error": "model not found"})]))
        assert asyncio.run(reg.pull_model("nope", "http://localhost:11434")) is False

    def test_connection_failure_returns_false(self, fake_httpx):
        fake_httpx(httpx.ConnectError("daemon down"))
        assert asyncio.run(reg.pull_model("llava:7b", "http://localhost:11434")) is False

    def test_progress_callback_errors_are_swallowed(self, fake_httpx):
        def boom(_status):
            raise RuntimeError("ui closed")

        fake_httpx(_FakeStream(200, [json.dumps({"status": "verifying"})]))
        assert asyncio.run(
            reg.pull_model("llava:7b", "http://localhost:11434", on_progress=boom)
        ) is True
