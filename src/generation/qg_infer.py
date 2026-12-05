"""Question generation at inference time.

Backends, in priority order (the active one is exposed via ``self.status`` and shown in the UI):
  1. fine-tuned FLAN-T5 checkpoint (models/qg_flan_t5)        -> "fine-tuned"
  2. zero-shot FLAN-T5 from the Hub (only if allow_zero_shot)  -> "zero-shot"  (pretrained, NOT fine-tuned)
  3. rule-based templates                                      -> "rule-based baseline"

The rule-based templates are a functional fallback so the app works without trained models.
They are NOT a learned Bloom-conditioned generator; Apply-level templates are simple scenario
frames, not genuine application questions.
"""
from __future__ import annotations
import re
from pathlib import Path

from src.generation import prompts
from src.schema import ComponentStatus
from src.utils.config import load_config, project_path
from src.utils.logging_utils import get_logger

log = get_logger("generation.qg")


def _blank(evidence: str, answer: str) -> str:
    out = re.sub(re.escape(answer), "_____", evidence, count=1, flags=re.I)
    return out if out != evidence else evidence + " (blank: " + "_____" + ")"


def _short(text: str, n: int = 28) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


def template_question(evidence: str, answer: str, bloom: str, qtype: str, attempt: int = 0) -> str:
    cloze = _blank(evidence, answer)
    m = re.match(r"^[A-Z]?[\w\-]+(?:\s+[\w\-]+){0,3}?\s+(?:is|are|refers to|means|is called|are called)\s+(?P<rest>.+)$", evidence)
    is_def = bool(m) and evidence.lower().startswith(answer.lower())
    rest = _short(m.group("rest").rstrip(".")) if m else ""
    v = attempt % 2
    if qtype == "mcq":
        if bloom == "remember":
            if is_def and v == 0:
                return f"Which term is described as: \"{rest}\"?"
            return f"Fill in the blank: {_short(cloze, 40)}"
        if bloom == "understand":
            return (f"Based on the passage, which option best completes this idea? {_short(cloze, 40)}" if v == 0 else
                    f"Which of the following best explains the passage statement: \"{_short(cloze, 40)}\"?")
        return (f"Suppose you must use the idea \"{_short(cloze, 30)}\" in a new situation. "
                f"Which concept fills the blank?")
    if bloom == "remember":
        return f"What is meant by {answer} according to the passage?" if v == 0 else f"State what the passage says about {answer}."
    if bloom == "understand":
        return (f"Explain, in your own words, what the passage says about {answer}." if v == 0 else
                f"Describe why {answer} is important, based on the passage.")
    return (f"Suppose you meet a new situation where {answer} matters. Describe how the idea in the passage "
            f"(\"{_short(evidence, 22)}\") would apply." if v == 0 else
            f"Give an example of how {answer} could be used in practice, and explain your reasoning using the passage.")


class QuestionGenerator:
    def __init__(self, checkpoint: str | None = None, allow_zero_shot: bool = False, device: str | None = None):
        cfg = load_config()
        self.cfg = cfg["generation"]
        self.model = self.tok = None
        self.mode = "rule"
        self.status = ComponentStatus("Question generator", "rule-based baseline",
                                      "template questions; no fine-tuned model found")
        ckpt = Path(checkpoint) if checkpoint else project_path(cfg["models"]["qg_finetuned"])
        if (ckpt / "config.json").exists():
            self._load(str(ckpt), "finetuned", ComponentStatus("Question generator", "fine-tuned", f"FLAN-T5 from {ckpt.name}"), device)
        elif allow_zero_shot:
            name = cfg["models"]["qg_base"]
            self._load(name, "zeroshot", ComponentStatus("Question generator", "zero-shot",
                                                         f"{name} (pretrained, NOT fine-tuned)"), device)

    def _load(self, path, mode, status, device):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            self.mode, self.status = mode, status
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load QG model from %s (%s). Using templates.", path, str(e)[:120])
            self.model = None

    @property
    def answer_is_topic(self) -> bool:
        """Template questions are topic-based ('Explain X...'): X is expected in the question and the
        ideal answer is the evidence sentence, so the answer-leak check does not apply to them."""
        return self.model is None

    def generate(self, context: str, answer: str, bloom: str, qtype: str, evidence: str = "", attempt: int = 0) -> str:
        if self.model is None:
            return template_question(evidence or context, answer, bloom, qtype, attempt)
        if self.mode == "finetuned":
            src = prompts.qg_input(context, answer, bloom, qtype, evidence)
        else:  # zero-shot: natural-language instruction FLAN-T5 was trained to follow
            src = (f"Read the passage and write one {'multiple-choice' if qtype == 'mcq' else 'short-answer'} "
                   f"question whose answer is \"{answer}\".\nPassage: {prompts.trim_context(context, evidence)}")
        enc = self.tok(src, return_tensors="pt", truncation=True, max_length=self.cfg["max_input_len"]).to(self.device)
        kw = dict(max_new_tokens=self.cfg["max_question_len"])
        if attempt == 0:
            kw.update(num_beams=self.cfg["num_beams"])
        else:   # retries sample, so they differ from the first (beam) attempt
            kw.update(do_sample=True, top_p=0.9, temperature=min(1.2, 0.7 + 0.15 * attempt))
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()
