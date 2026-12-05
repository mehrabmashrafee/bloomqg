"""Distractor *candidate* generation (validation/selection happens in validation.distractor_filter).

  1. fine-tuned FLAN-T5 distractor model (models/dg_flan_t5) -> over-generates candidates
  2. rule-based fallback: concept-based pool from the SAME document (other extracted answers
     of similar kind/length). Labelled "rule-based baseline".
"""
from __future__ import annotations
import re
from pathlib import Path

from src.generation import prompts
from src.schema import ComponentStatus
from src.utils.config import load_config, project_path
from src.utils.logging_utils import get_logger

log = get_logger("generation.dg")


def _kind(text: str) -> str:
    return "number" if re.fullmatch(r"[\d.,\s%]+\w{0,8}", text.strip()) else "text"


class DistractorGenerator:
    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        cfg = load_config()
        self.cfg = cfg["distractors"]
        self.model = self.tok = None
        self.status = ComponentStatus("Distractor generator", "rule-based baseline",
                                      "concept pool from the same document; no fine-tuned model found")
        ckpt = Path(checkpoint) if checkpoint else project_path(cfg["models"]["dg_finetuned"])
        if (ckpt / "config.json").exists():
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                self.torch = torch
                self.tok = AutoTokenizer.from_pretrained(ckpt)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(ckpt).eval()
                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                self.status = ComponentStatus("Distractor generator", "fine-tuned", f"FLAN-T5 from {ckpt.name}")
            except Exception as e:  # noqa: BLE001
                log.warning("Could not load DG model (%s). Using concept pool.", str(e)[:120])
                self.model = None

    def candidates(self, question: str, answer: str, context: str, evidence: str, pool: list[str], n: int | None = None) -> list[str]:
        n = n or self.cfg["num_candidates"]
        out: list[str] = []
        if self.model is not None:
            src = prompts.dg_input(context, question, answer, evidence)
            enc = self.tok(src, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with self.torch.no_grad():
                beams = self.model.generate(**enc, max_new_tokens=96, num_beams=max(4, n // 2), num_return_sequences=max(4, n // 2))
                samples = self.model.generate(**enc, max_new_tokens=96, do_sample=True, top_p=0.92, temperature=1.0,
                                              num_return_sequences=n)
            for seq in list(beams) + list(samples):
                out += prompts.parse_distractors(self.tok.decode(seq, skip_special_tokens=True))
        # concept pool: same-document answers of similar kind and length (always added; gives the filter more options)
        ak, aw = _kind(answer), len(answer.split())
        for p in pool:
            if (p.lower() != answer.lower() and _kind(p) == ak and abs(len(p.split()) - aw) <= 2
                    and p[:1].isupper() == answer[:1].isupper()):
                out.append(p)
        seen, uniq = set(), []
        for c in out:
            if c.lower() not in seen:
                seen.add(c.lower())
                uniq.append(c)
        return uniq
