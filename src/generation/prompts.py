"""Single source of truth for model input/output formats (used by BOTH training and inference)."""
from __future__ import annotations
import re

DIST_SEP = " ||| "
UNKNOWN_BLOOM = "unspecified"


def trim_context(context: str, evidence: str, max_words: int = 220) -> str:
    """Keep a window of the context around the evidence so truncation never removes it."""
    words = context.split()
    if len(words) <= max_words:
        return context
    idx = context.find(evidence) if evidence else -1
    if idx < 0:
        return " ".join(words[:max_words])
    before = len(context[:idx].split())
    start = max(0, before - (max_words - len(evidence.split())) // 2)
    return " ".join(words[start:start + max_words])


def qg_input(context: str, answer: str, bloom: str | None, qtype: str, evidence: str = "", max_words: int = 220) -> str:
    ctx = trim_context(context, evidence, max_words)
    return f"generate question | bloom: {bloom or UNKNOWN_BLOOM} | type: {qtype} | answer: {answer} | context: {ctx}"


def dg_input(context: str, question: str, answer: str, evidence: str = "", max_words: int = 200) -> str:
    ctx = trim_context(context, evidence, max_words)
    return f"generate distractors | question: {question} | answer: {answer} | context: {ctx}"


def dg_target(distractors: list[str]) -> str:
    return DIST_SEP.join(d.strip() for d in distractors)


def parse_distractors(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\s*\|\|\|\s*", text) if p.strip()]
    seen, out = set(), []
    for p in parts:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out
