"""End-to-end generation pipeline.

text/PDF -> clean -> sentences -> candidate answers (+evidence) -> question generation
 -> quality gate (answerability + Bloom check, max N retries) -> [MCQ] distractors + validation
 -> GeneratedItem list (+ a report of what was rejected and why, + honest component labels)
"""
from __future__ import annotations
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from src.schema import GeneratedItem, ComponentStatus
from src.processing.text_utils import clean_text, split_sentences
from src.processing.concepts import extract_candidates, extract_key_concepts, evidence_for, backend_name
from src.generation.qg_infer import QuestionGenerator
from src.generation.dg_infer import DistractorGenerator
from src.bloom.predict import BloomPredictor
from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel
from src.validation.answerability import AnswerabilityChecker
from src.validation.distractor_filter import select_distractors
from src.utils.config import load_config
from src.utils.logging_utils import get_logger

log = get_logger("pipeline")


@dataclass
class GenerationReport:
    items: list[GeneratedItem] = field(default_factory=list)
    rejected: Counter = field(default_factory=Counter)
    components: list[ComponentStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_candidates: int = 0


class Pipeline:
    def __init__(self, use_models: bool = True, allow_zero_shot: bool = False, qg_checkpoint: str | None = None,
                 dg_checkpoint: str | None = None, bloom_checkpoint: str | None = None, seed: int = 42):
        self.cfg = load_config()
        self.rng = random.Random(seed)
        self.qg = QuestionGenerator(checkpoint=qg_checkpoint, allow_zero_shot=allow_zero_shot)
        self.dg = DistractorGenerator(checkpoint=dg_checkpoint)
        self.bloom = BloomPredictor(checkpoint=bloom_checkpoint)
        self.embedder = Embedder(use_model=use_models)
        self.nli = NLIModel(use_model=use_models)
        self.qa = AnswerabilityChecker(use_model=use_models)

    # ----------------------------------------------------------------- status
    def components(self) -> list[ComponentStatus]:
        return [ComponentStatus("Concept extraction", "rule-based baseline" if "rule" in backend_name() else "pretrained", backend_name()),
                self.qg.status, self.dg.status, self.bloom.status, self.embedder.status, self.nli.status, self.qa.status]

    def bloom_check_is_circular(self) -> bool:
        """True when the generator is template-based AND the classifier is the keyword heuristic:
        the 'verification' then only re-detects the cue words the template inserted."""
        return self.qg.status.kind == "rule-based baseline" and self.bloom.status.kind == "rule-based baseline"

    # --------------------------------------------------------------- generate
    def generate(self, text: str, bloom: str, qtype: str, num_questions: int = 5) -> GenerationReport:
        qcfg, gcfg = self.cfg["quality_gate"], self.cfg["generation"]
        rep = GenerationReport(components=self.components())
        text = clean_text(text)
        sents = split_sentences(text)
        if len(sents) < 2:
            rep.warnings.append("The text is too short; provide at least a few sentences.")
            return rep
        cands = extract_candidates(sents, top_k=max(num_questions * 3, 10))
        rep.n_candidates = len(cands)
        pool = [c.text for c in cands]
        if self.bloom_check_is_circular():
            rep.warnings.append("Bloom check is NOT independent: template generator + keyword classifier. "
                                "Train the Bloom classifier and QG model for a meaningful check.")
        if bloom == "apply" and self.qg.status.kind != "fine-tuned":
            rep.warnings.append("Apply-level questions here are simple scenario templates/zero-shot output, not learned application questions.")

        for cand in cands:
            if len(rep.items) >= num_questions:
                break
            ev = evidence_for(cand, sents)
            item = self._try_candidate(text, cand.text, ev, bloom, qtype, qcfg, gcfg, rep, pool)
            if item:
                rep.items.append(item)
        if len(rep.items) < num_questions:
            rep.warnings.append(f"Only {len(rep.items)} of {num_questions} questions passed the quality gate.")
        return rep

    def _try_candidate(self, context, answer, evidence, bloom, qtype, qcfg, gcfg, rep, pool):
        best, best_key = None, (-1.0, -1.0)
        for attempt in range(gcfg["max_regen_attempts"]):
            q = self.qg.generate(context, answer, bloom, qtype, evidence, attempt).strip()
            nw = len(q.split())
            if not (qcfg["min_question_words"] <= nw <= qcfg["max_question_words"]):
                rep.rejected["bad_length"] += 1
                continue
            leak_check = qtype == "mcq" or not self.qg.answer_is_topic
            if leak_check and re.search(re.escape(answer), q, flags=re.I) and "_____" not in q:
                rep.rejected["answer_leaked_in_question"] += 1
                continue
            ans_score, _ = self.qa.score(q, evidence if self.qa.model is None else context, answer)
            label, conf, _ = self.bloom.predict(q)
            match = label == bloom
            answerable = ans_score >= qcfg["min_answerability_f1"]
            key = (float(answerable), float(match) + conf * 0.01)
            if key > best_key:
                best_key = key
                best = (q, ans_score, label, conf, match, answerable, attempt + 1)
            if answerable and match:
                break
        if best is None:
            return None
        q, ans_score, label, conf, match, answerable, attempts = best
        if not answerable:
            rep.rejected["not_answerable"] += 1
            return None
        flags = []
        if not match:
            flags.append("bloom_mismatch_after_retries")
        if conf < qcfg["min_bloom_confidence"]:
            flags.append("bloom_low_confidence")
        if self.bloom_check_is_circular():
            flags.append("bloom_check_circular")
        item = GeneratedItem(qtype=qtype, question=q, answer=answer, evidence=evidence, requested_bloom=bloom,
                             predicted_bloom=label, bloom_confidence=round(conf, 3), bloom_match=match,
                             answerability=round(ans_score, 3), attempts=attempts, flags=flags,
                             generator=self.qg.status.label())
        if qtype == "mcq":
            cands = self.dg.candidates(q, answer, context, evidence, pool)
            sel = select_distractors(q, answer, evidence, cands, self.embedder, self.nli)
            if len(sel.distractors) < 3:
                rep.rejected["too_few_valid_distractors"] += 1
                return None
            if not sel.answer_clearly_best:
                item.flags.append("distractor_may_be_correct")
            options = [answer] + sel.distractors
            self.rng.shuffle(options)
            item.options, item.correct_idx = options, options.index(answer)
            item.explanation = f"The passage says: \"{evidence}\" Therefore the correct answer is \"{answer}\"."
        else:
            item.explanation = f"Ideal answer (from the passage): {evidence}"
            kc = extract_key_concepts(evidence, top_k=4)
            item.key_concepts = [answer] + [k for k in kc if k.lower() not in answer.lower() and answer.lower() not in k.lower()][:3]
        return item
