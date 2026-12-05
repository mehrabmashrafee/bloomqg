"""Tests use SYNTHETIC rows that mimic each dataset's documented layout (not real data)."""
import pytest
from src.data import loaders
from src.data.unify import build, passes_filters
from src.data.splits import group_split, assert_no_group_leakage
from src.schema import UnifiedRecord

CTX = ("The mitochondria is the organelle that produces most of the cell's ATP. "
       "It has a double membrane. The inner membrane is folded into cristae. "
       "Ribosomes build proteins from amino acids.")


def squad_row(i=0, ctx=CTX):
    return {"id": f"s{i}", "title": "Cell", "context": ctx, "question": "What produces most of the cell's ATP?",
            "answers": {"text": ["mitochondria"], "answer_start": [ctx.find("mitochondria")]}}


def test_squad_conversion_and_evidence():
    rec = next(loaders.from_squad([squad_row()]))
    assert rec.qtype == "subjective" and rec.answer == "mitochondria"
    assert rec.evidence.startswith("The mitochondria is the organelle")


def test_sciq_conversion_and_skips_missing_support():
    row = {"question": "What folds into cristae?", "correct_answer": "inner membrane", "distractor1": "ribosome",
           "distractor2": "nucleus", "distractor3": "cytoplasm", "support": CTX}
    rec = next(loaders.from_sciq([row]))
    assert rec.options[0] == "inner membrane" and rec.correct_idx == 0 and len(rec.distractors) == 3
    assert list(loaders.from_sciq([{**row, "support": ""}])) == []


def test_race_conversion_letter_to_answer():
    row = {"example_id": "e1", "article": CTX, "question": "What builds proteins?",
           "options": ["Ribosomes", "Cristae", "ATP", "Membrane"], "answer": "A"}
    rec = next(loaders.from_race([row]))
    assert rec.answer == "Ribosomes" and rec.correct_idx == 0 and "Ribosomes" not in rec.distractors


def test_loader_raises_clear_error_on_unexpected_schema():
    with pytest.raises(KeyError, match="expected fields"):
        list(loaders.from_squad([{"foo": "bar"}]))


def test_eduqg_requires_explicit_mapping_and_never_assumes_bloom():
    rows = [{"passage": CTX, "q": "What builds proteins?", "a": "Ribosomes", "d": ["Cristae", "ATP", "Membrane"]}]
    m = {"context": "passage", "question": "q", "answer": "a", "distractors": "d"}
    rec = next(loaders.from_eduqg_local(rows, m))
    assert rec.bloom is None and rec.bloom_source == "none"
    with pytest.raises(KeyError):
        list(loaders.from_eduqg_local(rows, {"context": "passage"}))


def test_filters_and_weak_labels_and_no_leakage():
    recs = []
    for i in range(30):
        ctx = CTX + f" Fact number {i} is unique to this passage."
        recs += list(loaders.from_squad([squad_row(i, ctx), {**squad_row(1000 + i, ctx), "question": "Explain why mitochondria matter?"}]))
    splits, stats = build(recs)
    assert stats["kept"] > 0
    assert_no_group_leakage(splits)
    assert sum(stats["per_split"].values()) == stats["kept"]
    assert all(r.bloom_source in ("weak", "none") for s in splits.values() for r in s)
    # a weakly labelled question must have an actual cue
    assert any(r.bloom == "understand" for s in splits.values() for r in s)


def test_invalid_records_rejected():
    r = UnifiedRecord(id="x", source="squad", context="c " * 5, question="Hi?", answer="a")
    assert passes_filters(r) == (False, "question_length")


def test_group_split_detects_leak():
    a = UnifiedRecord(id="1", source="s", context="c", question="q q q", answer="a", group="g")
    b = UnifiedRecord(id="2", source="s", context="c", question="q q q2", answer="a", group="g")
    with pytest.raises(AssertionError):
        assert_no_group_leakage({"train": [a], "test": [b]})
