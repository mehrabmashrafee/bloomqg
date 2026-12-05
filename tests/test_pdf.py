import pymupdf
import pytest
from src.processing.pdf_extract import extract_text_from_pdf, load_input, PDFExtractionError

BODY = ("Photosynthesis is the process by which green plants convert light energy into chemical energy. "
        "It takes place mainly in the chloroplasts of leaf cells where chlorophyll absorbs light. ") * 2


def _make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_real_pdf_bytes():
    out = extract_text_from_pdf(_make_pdf(BODY))
    assert "Photosynthesis" in out and "chloroplasts" in out


def test_blank_pdf_raises_clear_error():
    doc = pymupdf.open(); doc.new_page(); data = doc.tobytes(); doc.close()
    with pytest.raises(PDFExtractionError):
        extract_text_from_pdf(data)


def test_load_input_prefers_pdf_then_text_and_validates():
    assert "chloroplasts" in load_input(pdf=_make_pdf(BODY))
    assert load_input(text="  Some   pasted   text.  ") == "Some pasted text."
    with pytest.raises(ValueError):
        load_input(text="   ")
