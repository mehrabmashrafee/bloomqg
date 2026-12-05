"""Inference wrapper for the Bloom classifier.

Uses the fine-tuned DistilBERT checkpoint if it exists; otherwise falls back to the
rule-based heuristic and *says so* through ``self.status``.
"""
from __future__ import annotations
from pathlib import Path

from src.schema import ComponentStatus, BLOOM_LEVELS
from src.bloom.heuristic import heuristic_predict
from src.utils.config import load_config, project_path
from src.utils.logging_utils import get_logger

log = get_logger("bloom.predict")


class BloomPredictor:
    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        cfg = load_config()
        ckpt = Path(checkpoint) if checkpoint else project_path(cfg["models"]["bloom_finetuned"])
        self.model = None
        self.tokenizer = None
        self.labels = list(BLOOM_LEVELS)
        self.status = ComponentStatus("Bloom classifier", "rule-based baseline",
                                      "no fine-tuned checkpoint found; heuristic cue score, not a probability")
        if (ckpt / "config.json").exists():
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                self.torch = torch
                self.tokenizer = AutoTokenizer.from_pretrained(ckpt)
                self.model = AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                id2label = self.model.config.id2label
                self.labels = [id2label[i] for i in range(len(id2label))]
                self.status = ComponentStatus("Bloom classifier", "fine-tuned", f"DistilBERT from {ckpt.name}")
            except Exception as e:  # noqa: BLE001
                log.warning("Could not load fine-tuned Bloom model (%s); using heuristic.", e)
                self.model = None

    def predict(self, question: str) -> tuple[str, float, dict[str, float]]:
        """Return (label, confidence, probabilities)."""
        if self.model is None:
            return heuristic_predict(question)
        enc = self.tokenizer(question, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(**enc).logits, dim=-1)[0].cpu().tolist()
        dist = {l: float(p) for l, p in zip(self.labels, probs)}
        label = max(dist, key=dist.get)
        return label, dist[label], dist
