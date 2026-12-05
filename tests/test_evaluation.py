import pytest
from src.evaluation.scorer import SubjectiveScorer
from src.evaluation.feedback import make_feedback
from src.evaluation.mcq_eval import evaluate_mcq
from src.schema import GeneratedItem
from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel

IDEAL = ("Water has high surface tension because hydrogen bonds hold water molecules together. "
         "These cohesive forces let insects walk on the surface.")
CONCEPTS = ["surface tension", "hydrogen bonds", "cohesive forces"]


@pytest.fixture(scope="module")
def sc():
    return SubjectiveScorer(Embedder(use_model=False), NLIModel(use_model=False))


def test_full_answer_gets_high_marks(sc):
    r = sc.score("Water has high surface tension since hydrogen bonds hold the molecules together through cohesive forces.", IDEAL, CONCEPTS)
    assert r.marks >= 4 and not r.missing


def test_missing_concept_is_reported_and_marks_lower(sc):
    full = sc.score("Surface tension comes from hydrogen bonds and cohesive forces between molecules.", IDEAL, CONCEPTS)
    part = sc.score("Water has high surface tension.", IDEAL, CONCEPTS)
    assert part.marks < full.marks
    assert "hydrogen bonds" in part.missing
    fb = make_feedback(part, IDEAL)
    assert "partially correct" in fb or "incomplete" in fb
    assert "hydrogen bonds" in fb and f"out of {int(part.max_marks)} marks" in fb


def test_contradiction_is_penalised(sc):
    ok = sc.score("Water has high surface tension because hydrogen bonds hold water molecules together.", IDEAL, CONCEPTS)
    bad = sc.score("Water has high surface tension because hydrogen bonds hold water molecules together. "
                   "Insects cannot walk on the surface.", IDEAL, CONCEPTS)
    assert bad.incorrect_claims, "negated claim should be flagged"
    assert bad.marks < ok.marks


def test_off_topic_and_empty_get_zero(sc):
    assert sc.score("The stock market closed higher on Tuesday after earnings.", IDEAL, CONCEPTS).marks == 0
    assert sc.score("", IDEAL, CONCEPTS).marks == 0
    assert "too short" in make_feedback(sc.score("idk", IDEAL, CONCEPTS))


def test_similarity_alone_cannot_give_marks(sc):
    """Copying unrelated words with no concept coverage must not earn marks via similarity."""
    r = sc.score("molecules water together walk insects", IDEAL, ["photosynthesis", "chlorophyll"])
    assert r.marks == 0


def test_marks_are_bounded_and_half_steps(sc):
    r = sc.score(IDEAL, IDEAL, CONCEPTS)
    assert 0 <= r.marks <= r.max_marks and (r.marks * 2).is_integer()


def test_mcq_evaluation():
    it = GeneratedItem(qtype="mcq", question="q?", answer="a", evidence="Evidence sentence.", requested_bloom="remember",
                       options=["x", "a", "y", "z"], correct_idx=1, explanation="Because evidence.")
    good, bad, none = evaluate_mcq(it, 1), evaluate_mcq(it, 0), evaluate_mcq(it, None)
    assert good.correct and good.score == 1 and bad.score == 0 and not none.correct
    assert "\"a\"" in bad.feedback and bad.evidence == "Evidence sentence."
