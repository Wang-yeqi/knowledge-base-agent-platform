from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


def parse_document(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...]. Unsupported formats fall back to UTF-8 text."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        pages: list[tuple[int, str]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((page_number, text))
        return pages

    if suffix == ".docx":
        document = DocxDocument(BytesIO(data))
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        return [(1, text)] if text.strip() else []

    if suffix in {".md", ".markdown", ".txt"}:
        text = data.decode("utf-8", errors="ignore")
        return [(1, text)] if text.strip() else []

    text = data.decode("utf-8", errors="ignore")
    if not text.strip():
        raise ValueError("无法解析文件：只支持 PDF / DOCX / MD / TXT")
    return [(1, text)]
