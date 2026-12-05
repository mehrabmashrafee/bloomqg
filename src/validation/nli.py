"""Natural Language Inference (pretrained DeBERTa cross-encoder; NOT fine-tuned by us).

Used as a *filter / signal*, never an oracle: "not entailed" does not prove "wrong".
Premises should be short (the evidence sentence), not the whole passage.
Fallback (labelled): lexical-overlap entailment proxy + negation-mismatch contradiction proxy.
"""
from __future__ import annotations
import re

from src.schema import ComponentStatus
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.processing.concepts import _tokens

log = get_logger("validation.nli")
_NEG = re.compile(r"\b(not|no|never|none|cannot|can't|isn't|aren't|doesn't|don't|without|neither|nor)\b", re.I)


class NLIModel:
    def __init__(self, model_name: str | None = None, use_model: bool = True, device: str | None = None):
        self.model = self.tok = None
        name = model_name or load_config()["models"]["nli"]
        self.status = ComponentStatus("NLI", "rule-based baseline", "lexical-overlap proxy (DeBERTa NLI not loaded)")
        if use_model:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(name)
                self.model = AutoModelForSequenceClassification.from_pretrained(name).eval()
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                self.label_map = {i: l.lower() for i, l in self.model.config.id2label.items()}
                if not {"entailment", "contradiction", "neutral"} <= set(self.label_map.values()):
                    raise ValueError(f"unexpected NLI labels {self.label_map}")
                self.status = ComponentStatus("NLI", "pretrained", f"{name}")
            except Exception as e:  # noqa: BLE001
                log.warning("NLI model unavailable (%s). Using lexical fallback.", str(e)[:120])
                self.model = None

    def probs(self, premise: str, hypothesis: str) -> dict[str, float]:
        return self.probs_batch([(premise, hypothesis)])[0]

    def probs_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        if self.model is None:
            return [self._lexical(p, h) for p, h in pairs]
        enc = self.tok([p for p, _ in pairs], [h for _, h in pairs], return_tensors="pt", padding=True,
                       truncation=True, max_length=256).to(self.device)
        with self.torch.no_grad():
            pr = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
        return [{self.label_map[i]: row[i] for i in range(len(row))} for row in pr]

    @staticmethod
    def _lexical(premise: str, hypothesis: str) -> dict[str, float]:
        p, h = set(_tokens(premise)), set(_tokens(hypothesis))
        recall = len(p & h) / len(h) if h else 0.0
        neg_mismatch = bool(_NEG.search(premise)) != bool(_NEG.search(hypothesis))
        contra = 0.6 if (neg_mismatch and recall > 0.5) else 0.05
        ent = max(0.0, recall - (0.5 if neg_mismatch else 0.0))
        neu = max(0.0, 1.0 - ent - contra)
        z = ent + neu + contra
        return {"entailment": ent / z, "neutral": neu / z, "contradiction": contra / z}
