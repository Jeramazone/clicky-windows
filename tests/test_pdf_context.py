import sys
import types

import pytest

from tutor_features import pdf_context


class TestPlainTextFiles:
    @pytest.mark.parametrize(
        "name", ["notes.txt", "readme.MD", "data.csv", "app.log", "main.py",
                 "app.js", "app.ts", "data.json", "conf.yaml", "conf.yml",
                 "page.html", "doc.xml", "query.sql"],
    )
    def test_readable_extensions(self, tmp_path, name):
        f = tmp_path / name
        f.write_text("hello notes")
        assert pdf_context.extract_text(f) == "hello notes"

    def test_accepts_a_string_path(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_text("from string path")
        assert pdf_context.extract_text(str(f)) == "from string path"

    def test_output_is_capped(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pdf_context, "MAX_CHARS_PER_DOC", 10)
        f = tmp_path / "notes.txt"
        f.write_text("y" * 100)
        assert pdf_context.extract_text(f) == "y" * 10

    def test_invalid_utf8_is_replaced_not_raised(self, tmp_path):
        f = tmp_path / "notes.txt"
        f.write_bytes(b"caf\xff")
        assert pdf_context.extract_text(f).startswith("caf")


class TestMissingAndUnsupported:
    def test_missing_file(self, tmp_path):
        assert pdf_context.extract_text(tmp_path / "nope.txt") == ""

    def test_directory(self, tmp_path):
        assert pdf_context.extract_text(tmp_path) == ""

    def test_unknown_extension_returns_a_summary(self, tmp_path):
        f = tmp_path / "clip.mp4"
        f.write_bytes(b"\x00" * 2048)
        out = pdf_context.extract_text(f)
        assert "Unsupported file type: .mp4" in out
        assert "2 KB" in out

    def test_no_extension_is_reported(self, tmp_path):
        f = tmp_path / "LICENSE"
        f.write_bytes(b"x")
        assert "no extension" in pdf_context.extract_text(f)


class TestPdf:
    def _fake_pypdf(self, pages, raises=None):
        class FakePage:
            def __init__(self, text):
                self._text = text

            def extract_text(self):
                return self._text

        class FakeReader:
            def __init__(self, _path):
                if raises:
                    raise raises
                self.pages = [FakePage(t) for t in pages]

        return types.SimpleNamespace(PdfReader=FakeReader)

    def test_pages_are_labelled(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pypdf", self._fake_pypdf(["alpha", "beta"]))
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4")
        out = pdf_context.extract_text(f)
        assert "[Page 1]\nalpha" in out
        assert "[Page 2]\nbeta" in out

    def test_blank_pages_are_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pypdf", self._fake_pypdf(["", "  ", "real"]))
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4")
        out = pdf_context.extract_text(f)
        assert "[Page 3]\nreal" in out
        assert "[Page 1]" not in out

    def test_extraction_stops_at_the_char_budget(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pdf_context, "MAX_CHARS_PER_DOC", 30)
        monkeypatch.setitem(sys.modules, "pypdf", self._fake_pypdf(["a" * 50, "b" * 50]))
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4")
        out = pdf_context.extract_text(f)
        assert len(out) == 30
        assert "b" not in out

    def test_reader_failure_is_reported(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pypdf",
                            self._fake_pypdf([], raises=ValueError("encrypted")))
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4")
        assert pdf_context.extract_text(f) == "(failed to read PDF: encrypted)"

    def test_missing_dependency_tells_the_user_what_to_install(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "pypdf", None)
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF-1.4")
        assert pdf_context.extract_text(f) == "(install `pypdf` to read doc.pdf)"


class TestDocx:
    def _fake_docx(self, paragraphs, raises=None):
        class FakeParagraph:
            def __init__(self, text):
                self.text = text

        def Document(_path):
            if raises:
                raise raises
            return types.SimpleNamespace(
                paragraphs=[FakeParagraph(t) for t in paragraphs]
            )

        return types.SimpleNamespace(Document=Document)

    def test_paragraphs_are_joined_and_blanks_dropped(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "docx",
                            self._fake_docx(["one", "   ", "two"]))
        f = tmp_path / "doc.docx"
        f.write_bytes(b"PK")
        assert pdf_context.extract_text(f) == "one\ntwo"

    def test_failure_is_reported(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "docx",
                            self._fake_docx([], raises=ValueError("corrupt")))
        f = tmp_path / "doc.docx"
        f.write_bytes(b"PK")
        assert pdf_context.extract_text(f) == "(failed to read DOCX: corrupt)"

    def test_missing_dependency(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "docx", None)
        f = tmp_path / "doc.docx"
        f.write_bytes(b"PK")
        assert pdf_context.extract_text(f) == "(install `python-docx` to read doc.docx)"


class TestFormatForPrompt:
    def test_wraps_text_with_filename_and_markers(self):
        out = pdf_context.format_for_prompt("notes.pdf", "chemistry stuff")
        assert "[USER-ATTACHED DOCUMENT: notes.pdf]" in out
        assert "--- begin document ---" in out
        assert "chemistry stuff" in out
        assert "--- end document ---" in out

    @pytest.mark.parametrize("text", ["", "   ", "\n\t"])
    def test_blank_text_produces_nothing(self, text):
        assert pdf_context.format_for_prompt("notes.pdf", text) == ""
