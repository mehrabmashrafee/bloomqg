"""Shared data structures.

Two layers:
  * UnifiedRecord  - one training/eval example (JSONL on disk).
  * GeneratedItem  - one question produced by the pipeline at inference time.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional

BLOOM_LEVELS = ["remember", "understand", "apply"]
BLOOM_SOURCES = ("human", "weak", "none")


@dataclass
class UnifiedRecord:
    id: str
    source: str                       # squad | sciq | race | eduqg | ...
    context: str
    question: str
    answer: str
    evidence: str = ""                # supporting sentence (best effort)
    qtype: str = "subjective"         # subjective | mcq
    options: list[str] = field(default_factory=list)
    correct_idx: Optional[int] = None
    distractors: list[str] = field(default_factory=list)
    bloom: Optional[str] = None       # remember | understand | apply | None
    bloom_source: str = "none"        # human | weak | none
    group: str = ""                   # passage/document id used for leak-free splitting
    split: str = ""                   # train | val | test

    def to_dict(self) -> dict:
        return asdict(self)

    def is_valid(self) -> bool:
        """Basic sanity check used during preprocessing."""
        if not self.context.strip() or not self.question.strip() or not self.answer.strip():
            return False
        if self.bloom is not None and self.bloom not in BLOOM_LEVELS:
            return False
        if self.bloom_source not in BLOOM_SOURCES:
            return False
        if self.qtype == "mcq" and len(self.distractors) < 1 and len(self.options) < 2:
            return False
        return True


@dataclass
class ComponentStatus:
    """Honest labelling of what is actually running (shown in the UI and the report)."""
    name: str
    kind: str          # "fine-tuned" | "pretrained" | "zero-shot" | "rule-based baseline"
    detail: str = ""

    def label(self) -> str:
        return f"{self.name}: {self.kind}" + (f" ({self.detail})" if self.detail else "")


@dataclass
class GeneratedItem:
    qtype: str                         # mcq | subjective
    question: str
    answer: str
    evidence: str
    requested_bloom: str
    predicted_bloom: Optional[str] = None
    bloom_confidence: Optional[float] = None
    bloom_match: Optional[bool] = None
    answerability: Optional[float] = None
    options: list[str] = field(default_factory=list)   # MCQ: shuffled, includes the answer
    correct_idx: Optional[int] = None
    explanation: str = ""
    key_concepts: list[str] = field(default_factory=list)
    attempts: int = 1
    flags: list[str] = field(default_factory=list)      # e.g. ["bloom_uncertain"]
    generator: str = ""                                  # which generator produced it

    def to_dict(self) -> dict:
        return asdict(self)
