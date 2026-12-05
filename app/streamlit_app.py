"""Streamlit front-end: upload/paste -> choose Bloom level & format -> generate -> take quiz -> feedback.

Run:  streamlit run app/streamlit_app.py
Env:  BLOOMQG_USE_MODELS=0   skip loading pretrained SBERT/NLI/QA (offline demo with rule-based fallbacks)
      BLOOMQG_ZERO_SHOT=1    allow zero-shot FLAN-T5 as generator when no fine-tuned checkpoint exists
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import Pipeline  # noqa: E402
from src.processing.pdf_extract import load_input, PDFExtractionError  # noqa: E402
from src.evaluation.mcq_eval import evaluate_mcq  # noqa: E402
from src.evaluation.scorer import SubjectiveScorer  # noqa: E402
from src.evaluation.feedback import make_feedback  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "sample_passage.txt"
BADGE = {"fine-tuned": "🟢", "pretrained": "🔵", "zero-shot": "🟡", "rule-based baseline": "🟠"}
FLAG_TEXT = {
    "bloom_mismatch_after_retries": "Bloom level could not be matched after retries",
    "bloom_low_confidence": "Bloom classifier confidence is low",
    "bloom_check_circular": "Bloom check is not independent (baseline generator + keyword classifier)",
    "distractor_may_be_correct": "A distractor may also be correct - review this item",
}

st.set_page_config(page_title="Bloom-Guided Question Generation", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading components (first run may download pretrained models)...")
def get_pipeline(use_models: bool, zero_shot: bool) -> Pipeline:
    return Pipeline(use_models=use_models, allow_zero_shot=zero_shot)


@st.cache_resource(show_spinner=False)
def get_scorer(use_models: bool) -> SubjectiveScorer:
    p = get_pipeline(use_models, os.getenv("BLOOMQG_ZERO_SHOT", "0") == "1")
    return SubjectiveScorer(p.embedder, p.nli)


use_models = os.getenv("BLOOMQG_USE_MODELS", "1") == "1"
zero_shot = os.getenv("BLOOMQG_ZERO_SHOT", "0") == "1"
pipe = get_pipeline(use_models, zero_shot)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("System components")
    st.caption("What is *actually* running right now:")
    for c in pipe.components():
        st.markdown(f"{BADGE.get(c.kind, '⚪')} **{c.name}** - {c.kind}  \n<small>{c.detail}</small>", unsafe_allow_html=True)
    st.caption("🟢 fine-tuned by us · 🔵 pretrained (not fine-tuned) · 🟡 zero-shot · 🟠 rule-based baseline")
    if not any(c.kind == "fine-tuned" for c in pipe.components()):
        st.warning("No fine-tuned model is loaded. Results come from baselines/pretrained components. "
                   "Train the models (see README) and restart.")

st.title("🎓 Bloom-Guided Question Generation & Answer Evaluation")
st.caption("Undergraduate Data Science project - question generation, validation, answer evaluation and feedback.")

# ------------------------------------------------------------------ input
tab_text, tab_pdf = st.tabs(["Paste text", "Upload PDF"])
with tab_text:
    default = SAMPLE.read_text() if SAMPLE.exists() else ""
    pasted = st.text_area("Educational text", value=default, height=220)
with tab_pdf:
    pdf_file = st.file_uploader("PDF (text-based; scanned PDFs are not supported)", type=["pdf"])

c1, c2, c3 = st.columns(3)
bloom = c1.selectbox("Bloom level", ["remember", "understand", "apply"])
qtype = c2.selectbox("Question type", ["mcq", "subjective"], format_func=lambda x: "Multiple-choice" if x == "mcq" else "Subjective")
n_q = c3.slider("Number of questions", 1, 10, 4)

if st.button("Generate questions", type="primary"):
    try:
        source_text = load_input(text=pasted, pdf=pdf_file.getvalue() if pdf_file else None)
        with st.spinner("Generating and validating questions..."):
            st.session_state.report = pipe.generate(source_text, bloom, qtype, n_q)
        st.session_state.results = None
        st.session_state.qtype = qtype
    except (PDFExtractionError, ValueError) as e:
        st.error(str(e))

rep = st.session_state.get("report")
if rep:
    for w in rep.warnings:
        st.warning(w)
    with st.expander("Generation report"):
        st.write(f"Candidate answers found: {rep.n_candidates}; questions kept: {len(rep.items)}")
        st.write("Rejected by the quality gate:", dict(rep.rejected) or "none")

    if rep.items:
        st.subheader("Quiz")
        with st.form("quiz"):
            answers = {}
            for i, it in enumerate(rep.items):
                st.markdown(f"**Q{i + 1}.** {it.question}")
                if it.qtype == "mcq":
                    answers[i] = st.radio("Choose one", range(len(it.options)), index=None,
                                          format_func=lambda k, it=it: it.options[k], key=f"q{i}", label_visibility="collapsed")
                else:
                    answers[i] = st.text_area("Your answer", key=f"q{i}", height=100, label_visibility="collapsed")
                st.divider()
            submitted = st.form_submit_button("Submit answers")
        if submitted:
            scorer = get_scorer(use_models)
            results, total, maximum = [], 0.0, 0.0
            for i, it in enumerate(rep.items):
                if it.qtype == "mcq":
                    r = evaluate_mcq(it, answers[i])
                    results.append((it, r, None)); total += r.score; maximum += r.max_score
                else:
                    r = scorer.score(answers[i] or "", it.explanation.replace("Ideal answer (from the passage): ", ""), it.key_concepts)
                    results.append((it, r, make_feedback(r))); total += r.marks; maximum += r.max_marks
            st.session_state.results = (results, total, maximum)

res = st.session_state.get("results")
if res:
    results, total, maximum = res
    st.subheader(f"Score: {total:g} / {maximum:g}")
    for i, (it, r, fb) in enumerate(results):
        with st.container(border=True):
            st.markdown(f"**Q{i + 1}.** {it.question}")
            if it.qtype == "mcq":
                (st.success if r.correct else st.error)(r.feedback.split(" The passage")[0])
                st.caption(f"Your answer: {r.selected} · Correct answer: {r.correct_answer}")
            else:
                st.info(fb)
                st.progress(min(1.0, r.marks / r.max_marks))
                st.caption(f"Key concepts - covered: {', '.join(r.covered) or '-'} · missing: {', '.join(r.missing) or '-'}")
            with st.expander("Supporting evidence from the source passage"):
                st.write(it.evidence)
            meta = (f"requested Bloom: {it.requested_bloom} · classifier: {it.predicted_bloom} "
                    f"(confidence {it.bloom_confidence}) · answerability: {it.answerability} · attempts: {it.attempts}")
            st.caption(meta + " · generator: " + it.generator)
            for f in it.flags:
                st.caption(f"⚠️ {FLAG_TEXT.get(f, f)}")
    st.caption("Bloom classification is a proxy estimate and does not guarantee the true cognitive level of a question.")
