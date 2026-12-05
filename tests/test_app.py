"""Drives the real Streamlit script headlessly (Streamlit's AppTest) with offline fallbacks."""
import os
import pytest

os.environ["BLOOMQG_USE_MODELS"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")


def _click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run(timeout=60)


def test_app_starts_and_shows_honest_status():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    assert "rule-based baseline" in sidebar and "No fine-tuned model is loaded" in " ".join(w.value for w in at.sidebar.warning)


def test_full_mcq_workflow():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[1].select("mcq")
    at = _click(at, "Generate questions")
    assert not at.exception and at.radio, "expected MCQ radios after generation"
    for r in at.radio:
        r.set_value(0)
    submit = next(b for b in at.button if b.label == "Submit answers")
    submit.click()
    at.run(timeout=60)
    assert not at.exception
    assert any(s.value.startswith("Score:") for s in at.subheader)


def test_full_subjective_workflow():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox[0].select("understand")
    at.selectbox[1].select("subjective")
    at = _click(at, "Generate questions")
    assert at.text_area and not at.exception
    at.text_area[-1].set_value("Hydrogen bonds hold water molecules together and cause surface tension.")
    next(b for b in at.button if b.label == "Submit answers").click()
    at.run(timeout=60)
    assert not at.exception and any(s.value.startswith("Score:") for s in at.subheader)
