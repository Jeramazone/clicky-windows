import asyncio
import json
import time

import httpx
import pytest

from ai import model_registry as mr


@pytest.fixture
def cache_dir(isolated_env):
    return isolated_env / "Clicky"


def _write_cache(provider, models, fetched_at=None):
    blob = {"fetched_at": time.time() if fetched_at is None else fetched_at,
            "models": models}
    mr._cache_path(provider).write_text(json.dumps(blob))


class TestPaths:
    def test_data_dir_is_created(self, cache_dir):
        assert mr._data_dir() == cache_dir
        assert cache_dir.is_dir()

    def test_cache_path_is_per_provider(self, cache_dir):
        assert mr._cache_path("claude") == cache_dir / "models_claude.json"

    def test_falls_back_to_home_without_localappdata(self, monkeypatch):
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        assert mr._data_dir().name == "Clicky"


class TestCachedModels:
    @pytest.mark.parametrize("provider", ["claude", "openai", "gemini"])
    def test_curated_fallback_when_cache_is_missing(self, provider, cache_dir):
        models = mr.cached_models(provider)
        assert models == mr._FALLBACKS[provider]

    def test_unknown_provider_has_no_fallback(self, cache_dir):
        assert mr.cached_models("mistral") == []

    def test_reads_the_cache_when_present(self, cache_dir):
        _write_cache("claude", [{"id": "claude-x", "label": "X", "vision": True}])
        assert mr.cached_models("claude")[0]["id"] == "claude-x"

    def test_corrupt_cache_falls_back(self, cache_dir):
        mr._cache_path("claude").write_text("{not json")
        assert mr.cached_models("claude") == mr._FALLBACKS["claude"]

    def test_empty_model_list_falls_back(self, cache_dir):
        _write_cache("claude", [])
        assert mr.cached_models("claude") == mr._FALLBACKS["claude"]

    def test_fallback_list_is_copied_not_shared(self, cache_dir):
        first = mr.cached_models("claude")
        first.clear()
        assert mr.cached_models("claude") == mr._FALLBACKS["claude"]


class TestCacheStaleness:
    def test_missing_cache_is_stale(self, cache_dir):
        assert mr.cache_is_stale("claude") is True

    def test_fresh_cache_is_not_stale(self, cache_dir):
        _write_cache("claude", [{"id": "a"}])
        assert mr.cache_is_stale("claude") is False

    def test_old_cache_is_stale(self, cache_dir):
        _write_cache("claude", [{"id": "a"}],
                     fetched_at=time.time() - mr.CACHE_TTL_SECONDS - 1)
        assert mr.cache_is_stale("claude") is True

    def test_custom_ttl(self, cache_dir):
        _write_cache("claude", [{"id": "a"}], fetched_at=time.time() - 100)
        assert mr.cache_is_stale("claude", ttl=10) is True
        assert mr.cache_is_stale("claude", ttl=1000) is False

    def test_corrupt_cache_is_stale(self, cache_dir):
        mr._cache_path("claude").write_text("garbage")
        assert mr.cache_is_stale("claude") is True


class TestModelIdsAndDefault:
    def test_model_ids(self, cache_dir):
        _write_cache("openai", [{"id": "gpt-a"}, {"id": "gpt-b"}])
        assert mr.model_ids("openai") == ["gpt-a", "gpt-b"]

    def test_best_default_prefers_a_vision_model(self, cache_dir):
        _write_cache("openai", [{"id": "text-only", "vision": False},
                                {"id": "sees-things", "vision": True}])
        assert mr.best_default("openai") == "sees-things"

    def test_best_default_falls_back_to_the_first_model(self, cache_dir):
        _write_cache("openai", [{"id": "text-only", "vision": False}])
        assert mr.best_default("openai") == "text-only"

    def test_best_default_is_none_without_models(self, cache_dir):
        assert mr.best_default("mistral") is None


def _install_fake_get(monkeypatch, payload, status_code=200):
    """Patch httpx.AsyncClient so fetchers see a canned JSON response."""
    calls = {}

    class FakeResponse:
        def __init__(self):
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("boom", request=None, response=None)

        def json(self):
            return payload

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def get(self, url, headers=None, params=None):
            calls.update(url=url, headers=headers, params=params)
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())
    return calls


class TestFetchClaude:
    def test_no_key_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "anthropic_api_key", None)
        assert asyncio.run(mr._fetch_claude()) == []

    def test_maps_ids_labels_and_sorts_newest_first(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "anthropic_api_key", "a-key")
        calls = _install_fake_get(monkeypatch, {"data": [
            {"id": "claude-haiku-4-5", "display_name": "Claude Haiku 4.5"},
            {"id": "claude-sonnet-4-6"},
            {"display_name": "no id at all"},
        ]})
        models = asyncio.run(mr._fetch_claude())
        assert [m["id"] for m in models] == ["claude-sonnet-4-6", "claude-haiku-4-5"]
        assert models[1]["label"] == "Claude Haiku 4.5"
        assert models[0]["label"] == "claude-sonnet-4-6"
        assert all(m["vision"] for m in models)
        assert calls["headers"]["x-api-key"] == "a-key"


class TestFetchOpenai:
    def test_no_key_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "openai_api_key", None)
        assert asyncio.run(mr._fetch_openai()) == []

    def test_filters_to_chat_models_and_flags_vision(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "openai_api_key", "o-key")
        _install_fake_get(monkeypatch, {"data": [
            {"id": "gpt-4o"},
            {"id": "gpt-4o"},                       # duplicate
            {"id": "o1-mini"},
            {"id": "text-embedding-3-small"},       # not a chat model
            {"id": "tts-1"},                        # not a chat model
            {"id": "gpt-4o-2024-08-06"},            # dated snapshot
            {},                                     # no id
        ]})
        models = asyncio.run(mr._fetch_openai())
        assert [m["id"] for m in models] == ["gpt-4o", "o1-mini"]
        assert {m["id"]: m["vision"] for m in models} == {"gpt-4o": True, "o1-mini": True}

    def test_authorization_header_is_set(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "openai_api_key", "o-key")
        calls = _install_fake_get(monkeypatch, {"data": []})
        asyncio.run(mr._fetch_openai())
        assert calls["headers"]["Authorization"] == "Bearer o-key"


class TestFetchGemini:
    def test_no_key_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "google_api_key", None)
        assert asyncio.run(mr._fetch_gemini()) == []

    def test_strips_prefix_and_skips_non_chat_models(self, monkeypatch):
        monkeypatch.setattr(mr.cfg, "google_api_key", "g-key")
        calls = _install_fake_get(monkeypatch, {"models": [
            {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash",
             "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/embedding-001",
             "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-1.0-pro",
             "supportedGenerationMethods": ["generateContent"]},
            {"name": "", "supportedGenerationMethods": ["generateContent"]},
        ]})
        models = asyncio.run(mr._fetch_gemini())
        assert [m["id"] for m in models] == ["gemini-2.5-flash", "gemini-1.0-pro"]
        assert models[0]["vision"] is True
        assert models[1]["vision"] is False
        assert calls["params"] == {"key": "g-key"}


class TestRefresh:
    def test_unknown_provider_raises(self, cache_dir):
        with pytest.raises(ValueError):
            asyncio.run(mr.refresh("mistral"))

    def test_writes_the_cache(self, cache_dir, monkeypatch):
        models = [{"id": "claude-x", "label": "X", "vision": True}]

        async def fake_fetch():
            return models

        monkeypatch.setitem(mr._FETCHERS, "claude", fake_fetch)
        assert asyncio.run(mr.refresh("claude")) == models
        blob = json.loads(mr._cache_path("claude").read_text())
        assert blob["models"] == models
        assert blob["fetched_at"] == pytest.approx(time.time(), abs=30)

    def test_empty_fetch_does_not_clobber_the_cache(self, cache_dir, monkeypatch):
        _write_cache("claude", [{"id": "kept", "vision": True}])

        async def fake_fetch():
            return []

        monkeypatch.setitem(mr._FETCHERS, "claude", fake_fetch)
        assert asyncio.run(mr.refresh("claude"))[0]["id"] == "kept"
        assert json.loads(mr._cache_path("claude").read_text())["models"][0]["id"] == "kept"


class TestRefreshAllStale:
    def test_only_stale_providers_are_refreshed(self, cache_dir, monkeypatch):
        _write_cache("openai", [{"id": "gpt-cached"}])

        async def one_model():
            return [{"id": "fresh", "vision": True}]

        async def boom():
            raise httpx.ConnectError("offline")

        monkeypatch.setitem(mr._FETCHERS, "claude", one_model)
        monkeypatch.setitem(mr._FETCHERS, "openai", one_model)
        monkeypatch.setitem(mr._FETCHERS, "gemini", boom)

        results = asyncio.run(mr.refresh_all_stale())
        assert results == {"claude": 1, "gemini": -1}
