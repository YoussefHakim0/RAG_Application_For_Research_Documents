"""Turn a file into pages of clean text.

Adding a document type means adding one function to LOADERS.
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium


class UnreadableDocument(ValueError):
    """The file has a supported type but no text could be read from it."""


@dataclass(frozen=True)
class Page:
    number: int
    text: str


def clean(text: str) -> str:
    """Normalise PDF text: ligatures, words split across lines, control characters."""
    text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
    # PDFium marks an end-of-line hyphen with U+FFFE; other PDFs keep a plain "-".
    text = re.sub(r"\ufffe\s*|(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return "".join(c for c in text if c == "\n" or unicodedata.category(c) != "Cc").strip()


def load_pdf(path: Path) -> list[Page]:
    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        raise UnreadableDocument(f"{path.name} is not a readable PDF: {exc}") from exc
    try:
        return [
            Page(i, clean(page.get_textpage().get_text_bounded()))
            for i, page in enumerate(pdf, start=1)
        ]
    finally:
        pdf.close()


def load_text(path: Path) -> list[Page]:
    return [Page(1, clean(path.read_text(encoding="utf-8", errors="replace")))]


LOADERS: dict[str, Callable[[Path], list[Page]]] = {
    ".pdf": load_pdf,
    ".md": load_text,
    ".txt": load_text,
}


def load(path: Path) -> list[Page]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnreadableDocument(
            f"{path.name}: unsupported type. Supported: {', '.join(sorted(LOADERS))}"
        )
    pages = [page for page in loader(path) if page.text]
    if not pages:
        raise UnreadableDocument(f"{path.name} has no text. Scanned PDFs need OCR first.")
    return pages
