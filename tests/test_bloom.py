from src.bloom.heuristic import heuristic_predict
from src.bloom.predict import BloomPredictor


def test_heuristic_levels():
    assert heuristic_predict("Define photosynthesis.")[0] == "remember"
    assert heuristic_predict("Explain why leaves appear green.")[0] == "understand"
    assert heuristic_predict("Suppose a plant is kept in the dark; what would happen to glucose production?")[0] == "apply"


def test_heuristic_no_cue_is_low_confidence_and_valid_probs():
    label, conf, dist = heuristic_predict("Photosynthesis chloroplast.")
    assert label == "remember" and conf < 0.4
    assert abs(sum(dist.values()) - 1.0) < 1e-6


def test_predictor_falls_back_and_labels_itself_honestly(tmp_path):
    p = BloomPredictor(checkpoint=str(tmp_path / "does_not_exist"))
    assert p.status.kind == "rule-based baseline"
    label, conf, dist = p.predict("Explain how plants make food.")
    assert label in dist and 0 <= conf <= 1
