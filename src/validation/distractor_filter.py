"""Select & validate MCQ distractors by combining several independent checks.

For every candidate we compute and keep diagnostics:
  * not empty / not identical to or containing the answer          (hard)
  * not a near-duplicate of the correct answer (Sentence-BERT)      (hard; ambiguity)
  * not entailed by the evidence sentence (NLI)                     (hard; might be a 2nd correct answer)
  * relevant to the question (SBERT sim) + same kind/length as answer (soft, used for ranking)
  * not a near-duplicate of an already chosen distractor            (hard)
No single score decides: cosine similarity alone cannot tell "plausible" from "also correct",
and NLI alone cannot tell "relevant" from "random". Passing all hard checks is required;
the soft scores only rank the survivors.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel
from src.utils.config import load_config


@dataclass
class Scored:
    text: str
    sim_answer: float = 0.0
    sim_question: float = 0.0
    entail: float = 0.0
    rejected: str = ""
    rank_score: float = 0.0


@dataclass
class Selection:
    distractors: list[str]
    answer_support: float                  # NLI entailment of the correct answer by the evidence (diagnostic)
    answer_clearly_best: bool
    diagnostics: list[Scored] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def _hyp(question: str, option: str) -> str:
    return f"{question.strip()} {option.strip()}"


def select_distractors(question: str, answer: str, evidence: str, candidates: list[str],
                       embedder: Embedder, nli: NLIModel, cfg: dict | None = None) -> Selection:
    c = cfg or load_config()["distractors"]
    want = c["num_final"]
    warnings: list[str] = []

    # --- diagnostic: is the correct answer supported by the evidence? ---
    ans_p = nli.probs(evidence, _hyp(question, answer))
    answer_support = ans_p["entailment"]

    scored = [Scored(text=t.strip()) for t in candidates if t and t.strip()]
    na = _norm(answer)
    for s in scored:                                         # cheap hard checks first
        nt = _norm(s.text)
        if not nt:
            s.rejected = "empty"
        elif nt == na or nt in na or na in nt:
            s.rejected = "same_as_or_overlaps_answer"
    live = [s for s in scored if not s.rejected]
    if live:
        texts = [s.text for s in live]
        for s, v in zip(live, embedder.pairwise(texts, [answer] * len(live))):
            s.sim_answer = v
        for s, v in zip(live, embedder.pairwise(texts, [question] * len(live))):
            s.sim_question = v
        for s, p in zip(live, nli.probs_batch([(evidence, _hyp(question, t)) for t in texts])):
            s.entail = p["entailment"]
        for s in live:
            if s.sim_answer > c["max_sbert_sim_to_answer"]:
                s.rejected = "near_duplicate_of_answer"
            elif s.entail > c["max_nli_entail_prob"]:
                s.rejected = "supported_by_evidence(ambiguous)"
    # soft ranking: relevant to question, similar-but-not-identical to answer, similar length
    aw = max(len(answer.split()), 1)
    survivors = [s for s in scored if not s.rejected]
    for s in survivors:
        len_pen = abs(len(s.text.split()) - aw) / max(aw, 3)
        s.rank_score = 0.5 * s.sim_question + 0.5 * s.sim_answer - 0.3 * len_pen - 0.5 * s.entail
        if s.sim_question < c["min_sbert_sim_to_question"] and s.sim_answer < 0.2:
            s.rank_score -= 0.3                              # looks unrelated
    survivors.sort(key=lambda s: -s.rank_score)

    chosen: list[Scored] = []
    for s in survivors:                                       # dedupe among chosen (ambiguity between distractors)
        if all(embedder.similarity(s.text, x.text) < 0.92 and _norm(s.text) != _norm(x.text) for x in chosen):
            chosen.append(s)
        else:
            s.rejected = "near_duplicate_of_other_distractor"
        if len(chosen) == want:
            break
    if len(chosen) < want:
        warnings.append(f"only {len(chosen)} valid distractors found (wanted {want})")
    best_d = max((s.entail for s in chosen), default=0.0)
    clearly_best = answer_support >= best_d
    if not clearly_best:
        warnings.append("a distractor is entailed more strongly than the correct answer")
    return Selection([s.text for s in chosen], answer_support, clearly_best, scored, warnings)
