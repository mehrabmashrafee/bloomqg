"""Find the supporting (evidence) sentence for an answer inside a context."""
from __future__ import annotations
import re

from src.processing.text_utils import split_sentences, Sentence
from src.processing.concepts import _tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def find_evidence(context: str, answer: str, question: str = "", answer_start: int | None = None
                  ) -> tuple[str, bool]:
    """Return (evidence_sentence, answer_found_verbatim).

    Strategy: (1) sentence containing the char offset ``answer_start`` if given,
    (2) first sentence containing the answer text, (3) best lexical overlap with
    question+answer. The bool tells callers whether the answer literally occurs
    in the evidence, which matters for span-based question generation.
    """
    sents = split_sentences(context)
    if not sents:
        return "", False
    if answer_start is not None and answer_start >= 0:
        for s in sents:
            if s.start <= answer_start < s.end:
                return s.text, answer.lower() in s.text.lower()
    ans = answer.lower().strip()
    if ans:
        pat = re.compile(r"(?<!\w)" + re.escape(ans) + r"(?!\w)", re.I)
        for s in sents:
            if pat.search(s.text):
                return s.text, True
    target = set(_tokens(question + " " + answer))
    best: Sentence = max(sents, key=lambda s: _jaccard(target, set(_tokens(s.text))))
    return best.text, False
