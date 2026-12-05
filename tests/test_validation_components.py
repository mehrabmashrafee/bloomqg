import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel
from src.validation.answerability import AnswerabilityChecker, token_f1


def test_embedder_fallback_is_labelled_and_sane():
    e = Embedder(use_model=False)
    assert e.status.kind == "rule-based baseline"
    assert e.similarity("plants make glucose", "plants make glucose") == pytest.approx(1.0)
    assert e.similarity("plants make glucose", "stock market crash") < 0.1
    m = e.matrix(["a b", "c d"], ["a b", "x y", "c d"])
    assert len(m) == 2 and len(m[0]) == 3 and m[0][0] == pytest.approx(1.0)


def test_nli_fallback_entails_and_detects_negation():
    n = NLIModel(use_model=False)
    assert n.status.kind == "rule-based baseline"
    prem = "Chlorophyll absorbs red and blue light."
    ent = n.probs(prem, "Chlorophyll absorbs red light.")
    contra = n.probs(prem, "Chlorophyll does not absorb red light.")
    assert ent["entailment"] > ent["contradiction"]
    assert contra["contradiction"] > contra["entailment"]
    assert abs(sum(ent.values()) - 1) < 1e-6


def test_token_f1():
    assert token_f1("the nucleus", "Nucleus") == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert token_f1("cell", "ribosome") == 0.0


def test_answerability_fallback():
    a = AnswerabilityChecker(use_model=False)
    ctx = "The nucleus stores DNA. The ribosome builds proteins."
    good, _ = a.score("What builds proteins?", ctx, "ribosome")
    bad, _ = a.score("What builds proteins?", ctx, "nucleus")
    assert good == 1.0 and bad == 0.0


def test_qa_model_code_path_with_tiny_random_model(tmp_path):
    """Exercises the real span-decoding code (windowing, offsets) with a tiny random model; answers are meaningless."""
    from smoke_test_training import make_tokenizers
    from transformers import BertConfig, BertForQuestionAnswering
    _, bert_tok = make_tokenizers()
    cfg = BertConfig(vocab_size=len(bert_tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, pad_token_id=bert_tok.pad_token_id)
    BertForQuestionAnswering(cfg).save_pretrained(tmp_path); bert_tok.save_pretrained(tmp_path)
    a = AnswerabilityChecker(model_name=str(tmp_path))
    assert a.status.kind == "pretrained"
    ctx = "the nucleus controls transport " * 80      # long enough to force windowing
    f1, pred = a.score("what controls transport?", ctx, "nucleus")
    assert 0.0 <= f1 <= 1.0 and isinstance(pred, str) and pred in ctx


def test_nli_model_code_path_with_tiny_random_model(tmp_path):
    from smoke_test_training import make_tokenizers
    from transformers import BertConfig, BertForSequenceClassification
    _, bert_tok = make_tokenizers()
    cfg = BertConfig(vocab_size=len(bert_tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, pad_token_id=bert_tok.pad_token_id, num_labels=3,
                     id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
                     label2id={"contradiction": 0, "entailment": 1, "neutral": 2})
    BertForSequenceClassification(cfg).save_pretrained(tmp_path); bert_tok.save_pretrained(tmp_path)
    n = NLIModel(model_name=str(tmp_path))
    assert n.status.kind == "pretrained"
    out = n.probs_batch([("the nucleus controls transport", "the nucleus controls"), ("a b", "c d")])
    assert len(out) == 2 and abs(sum(out[0].values()) - 1) < 1e-5
