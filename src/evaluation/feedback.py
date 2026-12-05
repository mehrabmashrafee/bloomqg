"""Constructive, rubric-grounded feedback text (template-based; every statement comes from the ScoreResult)."""
from __future__ import annotations

from src.evaluation.scorer import ScoreResult


def _join(xs: list[str]) -> str:
    xs = [f"\"{x}\"" for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def make_feedback(r: ScoreResult, ideal_answer: str = "") -> str:
    ratio = r.marks / r.max_marks if r.max_marks else 0
    if r.breakdown.get("reason"):
        return f"Your answer was too short to evaluate. You received {_fmt(r.marks)} out of {_fmt(r.max_marks)} marks."
    if r.off_topic:
        return ("Your answer does not seem to address the question. "
                f"You received 0 out of {_fmt(r.max_marks)} marks. Re-read the passage and try again.")
    verdict = "mostly correct" if ratio >= 0.8 else "partially correct" if ratio >= 0.4 else "incomplete"
    parts = [f"Your answer is {verdict}."]
    if r.covered:
        parts.append(f"You correctly covered {_join(r.covered)}.")
    if r.partial:
        parts.append(f"You touched on {_join(r.partial)}, but it needs to be stated more clearly.")
    if r.missing:
        parts.append(f"You missed {_join(r.missing)}.")
    for cl in r.incorrect_claims[:2]:
        parts.append(f"The statement \"{cl.sentence}\" conflicts with the source (check it against the passage).")
    parts.append(f"You received {_fmt(r.marks)} out of {_fmt(r.max_marks)} marks.")
    return " ".join(parts)
