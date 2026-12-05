"""MCQ answer evaluation (deterministic: exact index match + stored explanation + evidence)."""
from __future__ import annotations
from dataclasses import dataclass

from src.schema import GeneratedItem


@dataclass
class MCQResult:
    correct: bool
    score: float
    max_score: float
    selected: str
    correct_answer: str
    explanation: str
    evidence: str
    feedback: str


def evaluate_mcq(item: GeneratedItem, selected_idx: int | None, marks: float = 1.0) -> MCQResult:
    if item.qtype != "mcq" or item.correct_idx is None:
        raise ValueError("evaluate_mcq needs an MCQ item")
    correct_answer = item.options[item.correct_idx]
    if selected_idx is None:
        return MCQResult(False, 0.0, marks, "(no answer)", correct_answer, item.explanation, item.evidence,
                         f"No option selected. The correct answer is \"{correct_answer}\".")
    ok = selected_idx == item.correct_idx
    chosen = item.options[selected_idx]
    fb = ("Correct! " if ok else f"Incorrect. You chose \"{chosen}\", but the correct answer is \"{correct_answer}\". ") \
        + item.explanation
    return MCQResult(ok, marks if ok else 0.0, marks, chosen, correct_answer, item.explanation, item.evidence, fb)
