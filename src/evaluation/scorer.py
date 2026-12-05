"""Rubric-based scoring of subjective answers.

Marks come from KEY-CONCEPT COVERAGE and ANSWER CORRECTNESS, not from similarity alone:
  1. each key concept is 'covered' if the student's answer contains it (stem-aware lexical match)
     or a student sentence is semantically close to it (Sentence-BERT)   -> concept credit 1 / 0.5 / 0
  2. each student sentence is checked against the ideal answer with NLI; a sentence the ideal answer
     contradicts is an *incorrect claim* and subtracts marks
  3. overall semantic similarity is only used as an off-topic gate and reported - it never adds marks
The scorer is a transparent rubric, NOT a trained model. Validate it against human-scored answers
(src/evaluation/eval_scorer.py) before quoting it as reliable.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from src.processing.text_utils import split_sentences
from src.processing.concepts import _tokens
from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel
from src.utils.config import load_config


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _stems(text: str) -> set[str]:
    return {_stem(t) for t in _tokens(text)}


@dataclass
class ConceptResult:
    concept: str
    credit: float                  # 0, 0.5 or 1
    evidence_sentence: str = ""    # the student sentence that matched best
    method: str = ""               # lexical | semantic | none


@dataclass
class Claim:
    sentence: str
    contradiction: float
    entailment: float


@dataclass
class ScoreResult:
    marks: float
    max_marks: float
    concept_coverage: float
    concepts: list[ConceptResult] = field(default_factory=list)
    incorrect_claims: list[Claim] = field(default_factory=list)
    overall_similarity: float = 0.0
    off_topic: bool = False
    breakdown: dict = field(default_factory=dict)

    @property
    def covered(self) -> list[str]:
        return [c.concept for c in self.concepts if c.credit >= 1.0]

    @property
    def partial(self) -> list[str]:
        return [c.concept for c in self.concepts if 0 < c.credit < 1.0]

    @property
    def missing(self) -> list[str]:
        return [c.concept for c in self.concepts if c.credit == 0]


class SubjectiveScorer:
    def __init__(self, embedder: Embedder | None = None, nli: NLIModel | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()["scoring"]
        self.embedder = embedder or Embedder()
        self.nli = nli or NLIModel()

    def score(self, student_answer: str, ideal_answer: str, key_concepts: list[str]) -> ScoreResult:
        c = self.cfg
        mx = float(c["max_marks"])
        student = student_answer.strip()
        if len(student.split()) < 2:
            return ScoreResult(0.0, mx, 0.0, [ConceptResult(k, 0.0, method="none") for k in key_concepts],
                               breakdown={"reason": "answer empty or too short"})
        s_sents = [s.text for s in split_sentences(student)] or [student]
        s_stems = _stems(student)

        # ---- 1) concept coverage ----
        results: list[ConceptResult] = []
        sims = self.embedder.matrix(key_concepts, s_sents) if key_concepts else []
        for i, concept in enumerate(key_concepts):
            cs = _stems(concept)
            lex = len(cs & s_stems) / len(cs) if cs else 0.0
            j = max(range(len(s_sents)), key=lambda x: sims[i][x]) if s_sents else 0
            sem = sims[i][j] if sims else 0.0
            if lex >= 0.99 or (lex >= 0.6 and len(cs) > 1):
                credit, method = 1.0, "lexical"
            elif sem >= c["concept_covered_threshold"]:
                credit, method = 1.0, "semantic"
            elif sem >= c["concept_covered_threshold"] - 0.15 or lex >= 0.5:
                credit, method = 0.5, "semantic" if sem >= lex else "lexical"
            else:
                credit, method = 0.0, "none"
            results.append(ConceptResult(concept, credit, s_sents[j] if credit else "", method))
        # first concept (the target answer) is worth double
        weights = [2.0 if i == 0 else 1.0 for i in range(len(results))]
        coverage = sum(r.credit * w for r, w in zip(results, weights)) / sum(weights) if results else 0.0

        # ---- 2) incorrect claims via NLI against the ideal answer ----
        probs = self.nli.probs_batch([(ideal_answer, s) for s in s_sents])
        claims = [Claim(s, p["contradiction"], p["entailment"]) for s, p in zip(s_sents, probs)
                  if p["contradiction"] >= c["contradiction_threshold"]]

        # ---- 3) off-topic gate (similarity never adds marks) ----
        overall = self.embedder.similarity(student, ideal_answer)
        off_topic = overall < 0.12 and coverage < 0.2

        raw = coverage * mx
        penalty = min(raw, len(claims) * c["contradiction_penalty"] * mx)
        marks = 0.0 if off_topic else max(0.0, raw - penalty)
        marks = round(marks * 2) / 2                      # nearest half mark
        return ScoreResult(marks, mx, coverage, results, claims, overall, off_topic,
                           {"raw_from_concepts": round(raw, 2), "penalty_for_incorrect_claims": round(penalty, 2)})
