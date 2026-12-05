"""End-to-end pipeline test using ONLY the offline fallbacks (rule-based; no model downloads)."""
import pytest
from src.pipeline import Pipeline

TEXT = (
    "Photosynthesis is the process by which green plants convert light energy into chemical energy. "
    "It takes place mainly in the chloroplasts of leaf cells. "
    "Chlorophyll absorbs red and blue light, which drives the reaction. "
    "The process produces glucose and releases oxygen as a by-product. "
    "Respiration is the process that releases energy from glucose inside the mitochondria. "
    "Mitochondria are called the powerhouse of the cell. "
    "Water enters the plant through the roots and travels to the leaves. "
    "Stomata are tiny pores on leaves that allow carbon dioxide to enter."
)


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    d = tmp_path_factory.mktemp("none")
    return Pipeline(use_models=False, qg_checkpoint=str(d), dg_checkpoint=str(d), bloom_checkpoint=str(d))


def test_components_are_honestly_labelled(pipe):
    kinds = {c.name: c.kind for c in pipe.components()}
    assert kinds["Question generator"] == "rule-based baseline"
    assert kinds["Bloom classifier"] == "rule-based baseline"
    assert "fine-tuned" not in kinds.values()


@pytest.mark.parametrize("bloom", ["remember", "understand", "apply"])
def test_subjective_generation(pipe, bloom):
    rep = pipe.generate(TEXT, bloom, "subjective", 3)
    assert rep.items, rep.warnings
    for it in rep.items:
        assert it.evidence and it.question.endswith(("?", ".")) and it.key_concepts
        assert it.answer.lower() in TEXT.lower()
        assert "bloom_check_circular" in it.flags
    assert any("NOT independent" in w for w in rep.warnings)


def test_mcq_generation_has_valid_options_and_evidence(pipe):
    rep = pipe.generate(TEXT, "remember", "mcq", 3)
    assert rep.items, (rep.warnings, dict(rep.rejected))
    for it in rep.items:
        assert len(it.options) == 4 and len(set(o.lower() for o in it.options)) == 4
        assert it.options[it.correct_idx] == it.answer
        assert it.evidence in TEXT and it.evidence in it.explanation


def test_short_text_is_handled(pipe):
    rep = pipe.generate("Too short.", "remember", "mcq", 2)
    assert rep.items == [] and rep.warnings
