"""Round-trip answerability: can a pretrained extractive QA model recover the target answer
from (question, context)? Token-F1 between its answer and the target answer is the score.

This catches hallucinated / unanswerable generated questions and doubles as an automatic metric.
Pretrained QA model (not fine-tuned by us). Fallback is a labelled lexical proxy.
"""
from __future__ import annotations
import re
from collections import Counter

from src.schema import ComponentStatus
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.processing.concepts import _tokens
from src.processing.text_utils import split_sentences

log = get_logger("validation.answerability")


def token_f1(pred: str, gold: str) -> float:
    norm = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


class AnswerabilityChecker:
    def __init__(self, model_name: str | None = None, use_model: bool = True, device: str | None = None):
        self.model = self.tok = None
        name = model_name or load_config()["models"]["qa"]
        self.status = ComponentStatus("Answerability check", "rule-based baseline",
                                      "lexical proxy (extractive QA model not loaded)")
        if use_model:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForQuestionAnswering
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForQuestionAnswering.from_pretrained(name).eval()
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                self.status = ComponentStatus("Answerability check", "pretrained", f"extractive QA {name}")
            except Exception as e:  # noqa: BLE001
                log.warning("QA model unavailable (%s). Using lexical fallback.", str(e)[:120])
                self.model = None

    def answer(self, question: str, context: str, max_answer_tokens: int = 30) -> str:
        """Extractive answer span for (question, context). Long contexts are handled by windowing."""
        if self.model is None:
            return self._lexical_answer(question, context)
        enc = self.tok(question, context, return_tensors="pt", truncation="only_second", max_length=384,
                       stride=96, return_overflowing_tokens=True, return_offsets_mapping=True, padding=True)
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            out = self.model(**enc)
        best_score, best_text = -1e9, ""
        for i in range(out.start_logits.shape[0]):
            seq_ids = [1 if (o[1] > o[0]) else 0 for o in offsets[i].tolist()]
            cs = out.start_logits[i].cpu().tolist(); ce = out.end_logits[i].cpu().tolist()
            ctx_idx = [j for j, s in enumerate(enc["token_type_ids"][i].tolist() if "token_type_ids" in enc else [1] * len(seq_ids)) if seq_ids[j]]
            if not ctx_idx:
                ctx_idx = [j for j, s in enumerate(seq_ids) if s]
            for s in ctx_idx:
                for e in ctx_idx:
                    if s <= e < s + max_answer_tokens and cs[s] + ce[e] > best_score:
                        best_score = cs[s] + ce[e]
                        best_text = context[offsets[i][s][0]:offsets[i][e][1]]
        return best_text.strip()

    @staticmethod
    def _lexical_answer(question: str, context: str) -> str:
        """Fallback: sentence with highest question-word overlap (a weak proxy, labelled as such)."""
        q = set(_tokens(question))
        sents = split_sentences(context)
        if not sents:
            return ""
        return max(sents, key=lambda s: len(q & set(_tokens(s.text)))).text

    def score(self, question: str, context: str, target_answer: str) -> tuple[float, str]:
        """(answerability in [0,1], predicted answer)."""
        pred = self.answer(question, context)
        if self.model is None:
            # lexical proxy: does the retrieved sentence contain the target answer?
            hit = target_answer.lower() in pred.lower()
            return (1.0 if hit else 0.0), pred
        return token_f1(pred, target_answer), pred
