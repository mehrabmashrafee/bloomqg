"""Semantic similarity. Sentence-BERT if available (pretrained, not fine-tuned), else a bag-of-words fallback."""
from __future__ import annotations
import math
import re
from collections import Counter

from src.schema import ComponentStatus
from src.utils.config import load_config
from src.utils.logging_utils import get_logger

log = get_logger("validation.embeddings")


class Embedder:
    def __init__(self, model_name: str | None = None, use_model: bool = True):
        self._model = None
        name = model_name or load_config()["models"]["sbert"]
        self.status = ComponentStatus("Semantic similarity", "rule-based baseline",
                                      "bag-of-words cosine fallback (Sentence-BERT not loaded)")
        if use_model:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(name)
                self.status = ComponentStatus("Semantic similarity", "pretrained", f"Sentence-BERT {name}")
            except Exception as e:  # noqa: BLE001
                log.warning("Sentence-BERT unavailable (%s). Using bag-of-words fallback.", str(e)[:120])

    @staticmethod
    def _bow(text: str) -> Counter:
        return Counter(re.findall(r"[a-z0-9]+", text.lower()))

    @staticmethod
    def _cos_bow(a: Counter, b: Counter) -> float:
        num = sum(a[k] * b[k] for k in a if k in b)
        den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return num / den if den else 0.0

    def similarity(self, a: str, b: str) -> float:
        return self.pairwise([a], [b])[0]

    def pairwise(self, xs: list[str], ys: list[str]) -> list[float]:
        """Cosine similarity of xs[i] with ys[i]."""
        if not xs:
            return []
        if self._model is None:
            return [self._cos_bow(self._bow(x), self._bow(y)) for x, y in zip(xs, ys)]
        from sentence_transformers import util
        ea = self._model.encode(xs, convert_to_tensor=True, normalize_embeddings=True)
        eb = self._model.encode(ys, convert_to_tensor=True, normalize_embeddings=True)
        return [float(v) for v in (ea * eb).sum(-1).cpu()]

    def matrix(self, xs: list[str], ys: list[str]) -> list[list[float]]:
        """Full |xs| x |ys| cosine matrix."""
        if not xs or not ys:
            return [[] for _ in xs]
        if self._model is None:
            bx, by = [self._bow(x) for x in xs], [self._bow(y) for y in ys]
            return [[self._cos_bow(a, b) for b in by] for a in bx]
        ea = self._model.encode(xs, convert_to_tensor=True, normalize_embeddings=True)
        eb = self._model.encode(ys, convert_to_tensor=True, normalize_embeddings=True)
        return (ea @ eb.T).cpu().tolist()
