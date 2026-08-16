import io
import sys
import types

import pytest
from PIL import Image

from tutor_features import ocr


def _jpeg_bytes(color=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()


class TestNeedsOcr:
    @pytest.mark.parametrize(
        "query",
        [
            "read the error",
            "what does that say",
            "what does the message say",
            "what is this",
            "recite the paragraph",
            "READ THE CODE please",
            "what does the cell contain",
        ],
    )
    def test_trigger_phrases(self, query):
        assert ocr.needs_ocr(query) is True

    @pytest.mark.parametrize(
        "query",
        ["where is the search bar", "summarise the document", "how do i export a video"],
    )
    def test_non_trigger_phrases(self, query):
        assert ocr.needs_ocr(query) is False


class TestRunOcr:
    def test_returns_stripped_text(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "pytesseract",
            types.SimpleNamespace(
                image_to_string=lambda _img: "  Traceback (most recent call last)  \n",
                TesseractNotFoundError=RuntimeError,
            ),
        )
        assert ocr.run_ocr(_jpeg_bytes()) == "Traceback (most recent call last)"

    def test_missing_package_returns_empty_string(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "pytesseract", None)
        assert ocr.run_ocr(_jpeg_bytes()) == ""

    def test_missing_binary_returns_empty_string(self, monkeypatch):
        class TesseractNotFoundError(Exception):
            pass

        def boom(_img):
            raise TesseractNotFoundError()

        monkeypatch.setitem(
            sys.modules, "pytesseract",
            types.SimpleNamespace(image_to_string=boom,
                                  TesseractNotFoundError=TesseractNotFoundError),
        )
        assert ocr.run_ocr(_jpeg_bytes()) == ""

    def test_unreadable_image_returns_empty_string(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "pytesseract",
            types.SimpleNamespace(image_to_string=lambda _img: "text",
                                  TesseractNotFoundError=RuntimeError),
        )
        assert ocr.run_ocr(b"not an image") == ""

    def test_none_result_returns_empty_string(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "pytesseract",
            types.SimpleNamespace(image_to_string=lambda _img: None,
                                  TesseractNotFoundError=RuntimeError),
        )
        assert ocr.run_ocr(_jpeg_bytes()) == ""


class TestFormatForPrompt:
    def test_wraps_extracted_text(self):
        out = ocr.format_for_prompt("SyntaxError: invalid syntax")
        assert "[OCR-EXTRACTED TEXT FROM SCREEN]" in out
        assert "SyntaxError: invalid syntax" in out

    @pytest.mark.parametrize("text", ["", "   "])
    def test_blank_text_produces_nothing(self, text):
        assert ocr.format_for_prompt(text) == ""

    def test_long_text_is_truncated_to_the_prompt_budget(self):
        out = ocr.format_for_prompt("z" * 9000)
        assert "z" * 8000 in out
        assert "z" * 8001 not in out
