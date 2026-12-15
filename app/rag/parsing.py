"""Turn uploaded files into (page_number, text) pairs."""

from __future__ import annotations

import io
from dataclasses import dataclass

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx", ".csv"}


class UnsupportedFileError(ValueError):
    pass


@dataclass
class Page:
    number: int
    text: str


def extension_of(filename: str) -> str:
    dot = filename.rfind(".")
    return filename[dot:].lower() if dot != -1 else ""


def extract_pages(filename: str, data: bytes) -> list[Page]:
    ext = extension_of(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if ext == ".pdf":
        return _pdf(data)
    if ext == ".docx":
        return _docx(data)
    return [Page(1, data.decode("utf-8", errors="replace"))]


def _pdf(data: bytes) -> list[Page]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UnsupportedFileError("Password-protected PDFs are not supported")
        return [Page(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except PdfReadError as exc:
        raise UnsupportedFileError(f"Could not read PDF: {exc}") from exc


def _docx(data: bytes) -> list[Page]:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several error types for bad zips
        raise UnsupportedFileError(f"Could not read DOCX: {exc}") from exc
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return [Page(1, "\n".join(parts))]
