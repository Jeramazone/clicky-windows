"""
PDF / document context.

Drag a PDF onto the Clicky panel → its text is extracted and held as context
for the next question. *"Explain page 3 of my chemistry notes"* works because
the extracted text is appended to the system prompt.

Backend: pypdf (pure Python, no native deps). For .docx use python-docx.
For .txt / .md we just read the file. Anything else → plain bytes preview.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from clicky_logging import get_logger

log = get_logger(__name__)


# Ceiling per attachment so we don't blow past LLM context windows.
MAX_CHARS_PER_DOC = 60_000


class DocumentReadError(Exception):
    """Raised when an attachment cannot be turned into usable text."""


def extract_text(path: str | Path) -> str:
    """Extract text from an attachment.

    Raises DocumentReadError with a user-readable reason when the document
    cannot be read, so the caller can tell the user instead of silently
    attaching nothing.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise DocumentReadError("file not found")
    suf = p.suffix.lower()

    if suf in (".txt", ".md", ".csv", ".log", ".py", ".js", ".ts",
               ".json", ".yaml", ".yml", ".html", ".xml", ".sql"):
        try:
            return p.read_text(encoding="utf-8", errors="replace")[:MAX_CHARS_PER_DOC]
        except OSError as e:
            log.warning("Could not read %s: %s", p, e)
            raise DocumentReadError(str(e)) from e

    if suf == ".pdf":
        try:
            from pypdf import PdfReader   # type: ignore
        except ImportError as e:
            raise DocumentReadError("install `pypdf` to read PDFs") from e
        try:
            reader = PdfReader(str(p))
            chunks = []
            total = 0
            for i, page in enumerate(reader.pages):
                t = (page.extract_text() or "").strip()
                if not t:
                    continue
                chunk = f"\n[Page {i + 1}]\n{t}"
                chunks.append(chunk)
                total += len(chunk)
                if total >= MAX_CHARS_PER_DOC:
                    break
            text = "".join(chunks)[:MAX_CHARS_PER_DOC]
        except Exception as e:
            log.exception("PDF extraction failed for %s", p)
            raise DocumentReadError(f"failed to read PDF: {e}") from e
        if not text.strip():
            raise DocumentReadError("no extractable text (scanned PDF?)")
        return text

    if suf in (".docx",):
        try:
            from docx import Document   # type: ignore
        except ImportError as e:
            raise DocumentReadError("install `python-docx` to read .docx") from e
        try:
            doc = Document(str(p))
            text = "\n".join(par.text for par in doc.paragraphs if par.text.strip())
        except Exception as e:
            log.exception("DOCX extraction failed for %s", p)
            raise DocumentReadError(f"failed to read DOCX: {e}") from e
        if not text.strip():
            raise DocumentReadError("document contains no text")
        return text[:MAX_CHARS_PER_DOC]

    # Unknown file type — return a summary
    try:
        size_kb = p.stat().st_size / 1024
    except OSError as e:
        log.warning("Could not stat %s: %s", p, e)
        raise DocumentReadError(str(e)) from e
    return f"[Unsupported file type: {suf or 'no extension'}, {size_kb:.0f} KB]"


def format_for_prompt(filename: str, text: str) -> str:
    """Wrap extracted text so the LLM knows it's a user-attached document."""
    if not text.strip():
        return ""
    return (
        f"\n\n[USER-ATTACHED DOCUMENT: {filename}]\n"
        f"--- begin document ---\n{text}\n--- end document ---\n"
        "When the user asks about 'this PDF' / 'my notes' / 'page X', refer to "
        "the document above. Cite page numbers when present."
    )
