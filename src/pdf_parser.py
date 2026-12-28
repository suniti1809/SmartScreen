"""Resume document parser supporting PDF (PyMuPDF + pypdf fallback), DOCX, and TXT."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO


def extract_text_from_pdf_bytes(data: bytes) -> str:
    """Extract text from PDF bytes using PyMuPDF (fitz) with pypdf fallback."""
    text_parts: list[str] = []

    # Primary: PyMuPDF (fast, accurate reading order)
    try:
        import fitz  # pymupdf

        with fitz.open(stream=data, filetype="pdf") as doc:
            for page in doc:
                page_text = page.get_text("text")
                if page_text:
                    text_parts.append(page_text)
        joined = "\n".join(text_parts).strip()
        if joined:
            return joined
    except Exception:
        pass

    # Fallback: pypdf
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)
        return "\n".join(text_parts).strip()
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF document: {exc}") from exc


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract text from DOCX bytes using python-docx."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts).strip()


def extract_text_from_upload(filename: str, data: bytes) -> str:
    """Extract plain text from uploaded resume bytes based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(data)
    if ext == ".docx":
        return extract_text_from_docx_bytes(data)
    if ext in {".txt", ".md"}:
        return data.decode("utf-8", errors="ignore").strip()
    raise ValueError(f"Unsupported file format '{ext}' for '{filename}'. Use PDF, DOCX, or TXT.")


def extract_text_from_file(path: str | Path) -> str:
    """Read and extract text from a resume file path."""
    file_path = Path(path)
    return extract_text_from_upload(file_path.name, file_path.read_bytes())


def extract_text_from_stream(filename: str, stream: BinaryIO) -> str:
    """Read and extract text from a file-like upload stream."""
    return extract_text_from_upload(filename, stream.read())
