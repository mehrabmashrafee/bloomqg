"""PDF -> plain text. PyMuPDF first, pdfplumber as fallback."""
from __future__ import annotations
from pathlib import Path
from typing import BinaryIO, Union

from src.processing.text_utils import clean_text


class PDFExtractionError(RuntimeError):
    pass


def _extract_pymupdf(data: bytes) -> str:
    import pymupdf  # PyMuPDF >= 1.24 exposes `pymupdf`
    parts = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n\n".join(parts)


def _extract_pdfplumber(data: bytes) -> str:
    import io
    import pdfplumber
    parts = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text() or "")
    return "\n\n".join(parts)


def extract_text_from_pdf(source: Union[str, Path, bytes, BinaryIO]) -> str:
    """Return cleaned text from a PDF path, bytes or file-like object.

    Raises PDFExtractionError for unreadable or scanned (image-only) PDFs,
    because OCR is out of scope for this project.
    """
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    else:
        data = source.read()

    errors = []
    for fn in (_extract_pymupdf, _extract_pdfplumber):
        try:
            text = clean_text(fn(data))
            if len(text.split()) >= 20:
                return text
            errors.append(f"{fn.__name__}: too little text")
        except Exception as e:  # noqa: BLE001 - we want to try the next backend
            errors.append(f"{fn.__name__}: {e}")
    raise PDFExtractionError(
        "Could not extract usable text (the PDF may be scanned/image-only; OCR is not supported). "
        + " | ".join(errors)
    )


def load_input(text: str | None = None, pdf: Union[bytes, BinaryIO, str, Path, None] = None) -> str:
    """Entry point used by the app: pasted text or an uploaded PDF."""
    if pdf is not None:
        return extract_text_from_pdf(pdf)
    if text and text.strip():
        return clean_text(text)
    raise ValueError("Provide either pasted text or a PDF file.")
