import asyncio
import base64
import io

import httpx
import pytest
from PIL import Image

from ai import element_locator as el


def _jpeg_b64(width=1600, height=1000):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestPickResolution:
    @pytest.mark.parametrize(
        "size, expected",
        [
            ((1024, 768), (1024, 768)),      # 4:3
            ((2048, 1536), (1024, 768)),     # 4:3 at 2x
            ((1280, 800), (1280, 800)),      # 16:10
            ((2560, 1600), (1280, 800)),     # 16:10 at 2x
            ((1920, 1080), (1366, 768)),     # 16:9
            ((3840, 2160), (1366, 768)),     # 16:9 at 2x
        ],
    )
    def test_matches_by_aspect_ratio(self, size, expected):
        assert el._pick_resolution(*size) == expected

    def test_zero_height_does_not_divide_by_zero(self):
        assert el._pick_resolution(1920, 0) in [(r[0], r[1]) for r in el._CU_RESOLUTIONS]

    def test_ultrawide_picks_the_widest_ratio(self):
        assert el._pick_resolution(5120, 1440) == (1366, 768)


class TestResizeJpeg:
    def test_resizes_to_the_requested_size(self):
        raw = base64.b64decode(_jpeg_b64(1600, 1000))
        out = el._resize_jpeg(raw, 1280, 800)
        assert Image.open(io.BytesIO(out)).size == (1280, 800)

    def test_output_is_jpeg(self):
        raw = base64.b64decode(_jpeg_b64(800, 600))
        assert Image.open(io.BytesIO(el._resize_jpeg(raw, 1024, 768))).format == "JPEG"


def _install_fake_post(monkeypatch, payload=None, status_code=200, error=None):
    sent = {}

    class FakeResponse:
        def __init__(self):
            self.status_code = status_code

        def json(self):
            return payload or {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def post(self, url, json=None, headers=None):
            sent.update(url=url, json=json, headers=headers)
            if error:
                raise error
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: FakeClient())
    return sent


def _tool_use(x, y):
    return {"content": [{"type": "tool_use", "input": {"coordinate": [x, y]}}]}


def _detect(**kwargs):
    defaults = dict(
        screenshot_jpeg_b64=_jpeg_b64(1280, 800),
        original_width=1280,
        original_height=800,
        screen_index=0,
        user_question="where is the search bar?",
    )
    defaults.update(kwargs)
    return asyncio.run(el.detect_element(**defaults))


class TestDetectElement:
    def test_no_api_key_skips_the_request(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", None)

        def fail(*_a, **_k):
            raise AssertionError("no request expected without a key")

        monkeypatch.setattr(httpx, "AsyncClient", fail)
        assert _detect() is None

    def test_maps_computer_use_coords_to_screen_coords(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, _tool_use(640, 400))
        found = _detect()
        assert (found.x, found.y) == (640, 400)
        assert found.screen_index == 0

    def test_applies_physical_size_origin_and_dpi_scale(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, _tool_use(640, 400))
        found = _detect(
            physical_width=2560, physical_height=1600,
            physical_left=1920, physical_top=100, dpi_scale=2.0,
            screen_index=1,
        )
        # (640/1280)*2560 = 1280 (+1920 origin) / 2 dpi = 1600
        # (400/800)*1600  = 800  (+100 origin)  / 2 dpi = 450
        assert (found.x, found.y) == (1600, 450)
        assert found.screen_index == 1

    def test_zero_dpi_scale_is_treated_as_one(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, _tool_use(640, 400))
        assert _detect(dpi_scale=0).x == 640

    def test_out_of_range_coords_are_clamped(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, _tool_use(99999, -50))
        found = _detect()
        assert (found.x, found.y) == (1280, 0)

    def test_text_only_reply_yields_no_detection(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, {"content": [
            {"type": "text", "text": "no specific element"},
        ]})
        assert _detect() is None

    def test_malformed_coordinate_is_ignored(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, {"content": [
            {"type": "tool_use", "input": {"coordinate": [10]}},
            {"type": "tool_use", "input": {}},
        ]})
        assert _detect() is None

    def test_http_error_yields_no_detection(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, status_code=429)
        assert _detect() is None

    def test_transport_error_yields_no_detection(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        _install_fake_post(monkeypatch, error=httpx.ConnectError("offline"))
        assert _detect() is None

    def test_request_shape(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        sent = _install_fake_post(monkeypatch, _tool_use(1, 1))
        _detect(model="claude-opus-4-7")

        assert sent["url"] == el._API_URL
        assert sent["headers"]["x-api-key"] == "a-key"
        assert sent["headers"]["anthropic-beta"] == el._BETA_HEADER
        body = sent["json"]
        assert body["model"] == "claude-opus-4-7"
        tool = body["tools"][0]
        assert (tool["display_width_px"], tool["display_height_px"]) == (1280, 800)
        image, text = body["messages"][0]["content"]
        assert image["source"]["media_type"] == "image/jpeg"
        assert "where is the search bar?" in text["text"]

    def test_screenshot_is_resized_to_the_computer_use_resolution(self, monkeypatch):
        monkeypatch.setattr(el.cfg, "anthropic_api_key", "a-key")
        sent = _install_fake_post(monkeypatch, _tool_use(1, 1))
        _detect(screenshot_jpeg_b64=_jpeg_b64(1920, 1080),
                original_width=1920, original_height=1080)
        data = sent["json"]["messages"][0]["content"][0]["source"]["data"]
        assert Image.open(io.BytesIO(base64.b64decode(data))).size == (1366, 768)
