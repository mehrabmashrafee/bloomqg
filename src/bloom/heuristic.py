"""Rule-based Bloom-level baseline (verb / pattern cues).

IMPORTANT: this is a *baseline and weak-label source*, not a measure of true cognitive
complexity. The returned 'confidence' is a cue-strength score in [0,1], NOT a calibrated
probability. Questions with no cue default to 'remember' with low confidence.
"""
from __future__ import annotations
import re

# Order matters only for tie-breaking: higher levels win ties.
CUES = {
    "apply": [
        r"\bapply\b", r"\bcalculate\b", r"\bsolve\b", r"\bdemonstrate\b", r"\bsuppose\b", r"\bimagine\b",
        r"\bgiven that\b", r"\bscenario\b", r"\bwould happen if\b", r"\bwhat would\b", r"\buse\b.*\bto\b",
        r"\bpredict\b", r"\bin a situation\b", r"\bhow could\b", r"\bwhich .* would you\b", r"\bif a\b.*\bwhat\b",
    ],
    "understand": [
        r"\bexplain\b", r"\bdescribe\b", r"\bsummari[sz]e\b", r"\bwhy\b", r"\bhow does\b", r"\bhow do\b",
        r"\bcompare\b", r"\bcontrast\b", r"\bdiscuss\b", r"\binterpret\b", r"\bclassify\b", r"\bmain idea\b",
        r"\bin your own words\b", r"\bdifference between\b", r"\bwhat is the purpose\b", r"\bwhat is the role\b",
        r"\bwhat is the relationship\b", r"\billustrate\b", r"\bgive an example\b",
    ],
    "remember": [
        r"\bdefine\b", r"\blist\b", r"\bname\b", r"\bstate\b", r"\bidentify\b", r"\bwho\b", r"\bwhen\b",
        r"\bwhere\b", r"\bwhich\b", r"\bwhat is\b", r"\bwhat are\b", r"\bwhat was\b", r"\bhow many\b", r"\bhow much\b",
        r"\brecall\b", r"\bwhat does .* stand for\b",
    ],
}
_COMPILED = {lvl: [re.compile(p, re.I) for p in pats] for lvl, pats in CUES.items()}
_PRIORITY = ["apply", "understand", "remember"]


def heuristic_predict(question: str) -> tuple[str, float, dict[str, float]]:
    """Return (label, cue_strength, per-level scores)."""
    q = question.strip()
    hits = {lvl: sum(1 for rx in rxs if rx.search(q)) for lvl, rxs in _COMPILED.items()}
    total = sum(hits.values())
    if total == 0:
        return "remember", 0.34, {"remember": 0.34, "understand": 0.33, "apply": 0.33}
    best = max(_PRIORITY, key=lambda l: (hits[l], -_PRIORITY.index(l)))
    # an 'understand'/'apply' cue should beat a bare 'what is' remember cue
    if hits["apply"] and hits["apply"] >= hits["remember"]:
        best = "apply"
    elif hits["understand"] and hits["understand"] >= hits["remember"]:
        best = "understand"
    scores = {l: hits[l] / total for l in hits}
    strength = min(0.95, 0.5 + 0.2 * hits[best])
    return best, strength, scores
