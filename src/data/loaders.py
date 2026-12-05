"""Converters from raw dataset rows to UnifiedRecord.

Each converter takes an iterable of plain dicts (so it can be unit-tested without
downloading anything) and *raises KeyError with a clear message* if the expected
fields are absent - we never guess fields.

Field layouts below follow the public Hugging Face versions of the datasets and MUST be
re-verified with `python -m src.data.inspect_datasets` after downloading (the HF hub may
change). EduQG is read from a local file with an explicit field mapping, because we do
not assume a particular hosted schema or that it contains Bloom labels.
"""
from __future__ import annotations
import hashlib
from typing import Iterable, Iterator

from src.schema import UnifiedRecord
from src.processing.evidence import find_evidence

LICENSES = {
    "squad": "CC BY-SA 4.0 (SQuAD 1.1, Rajpurkar et al.)",
    "sciq": "CC BY-NC 3.0 (SciQ, Welbl et al.) - non-commercial research use only",
    "race": "Custom research-use-only terms (RACE, Lai et al.) - not for redistribution/commercial use",
    "eduqg": "Check the license shipped with your copy of EduQG before use",
}


def _need(row: dict, keys: list[str], source: str) -> None:
    missing = [k for k in keys if k not in row]
    if missing:
        raise KeyError(f"[{source}] expected fields {missing} not found. Row has: {sorted(row.keys())}. "
                       f"Run src.data.inspect_datasets and adapt the loader.")


def _gid(*parts: str) -> str:
    return hashlib.md5("||".join(parts).encode("utf-8")).hexdigest()[:12]


def from_squad(rows: Iterable[dict]) -> Iterator[UnifiedRecord]:
    """SQuAD 1.1: id, title, context, question, answers{text[], answer_start[]}."""
    for i, r in enumerate(rows):
        _need(r, ["context", "question", "answers"], "squad")
        texts, starts = r["answers"].get("text", []), r["answers"].get("answer_start", [])
        if not texts:
            continue
        ans, start = texts[0], (starts[0] if starts else None)
        ev, found = find_evidence(r["context"], ans, r["question"], start)
        yield UnifiedRecord(
            id=f"squad_{r.get('id', i)}", source="squad", context=r["context"], question=r["question"],
            answer=ans, evidence=ev, qtype="subjective", group=f"squad_{_gid(r['context'])}")


def from_sciq(rows: Iterable[dict]) -> Iterator[UnifiedRecord]:
    """SciQ: question, correct_answer, distractor1-3, support (support may be empty)."""
    for i, r in enumerate(rows):
        _need(r, ["question", "correct_answer", "distractor1", "distractor2", "distractor3"], "sciq")
        support = (r.get("support") or "").strip()
        if not support:
            continue       # no passage -> cannot do context-grounded generation or evidence display
        ans = r["correct_answer"]
        dist = [r["distractor1"], r["distractor2"], r["distractor3"]]
        ev, found = find_evidence(support, ans, r["question"])
        yield UnifiedRecord(
            id=f"sciq_{i}", source="sciq", context=support, question=r["question"], answer=ans, evidence=ev,
            qtype="mcq", options=[ans] + dist, correct_idx=0, distractors=dist, group=f"sciq_{_gid(support)}")


def from_race(rows: Iterable[dict]) -> Iterator[UnifiedRecord]:
    """RACE: article, question, options[4], answer ('A'-'D'). Answers are usually NOT verbatim spans."""
    for i, r in enumerate(rows):
        _need(r, ["article", "question", "options", "answer"], "race")
        letter = str(r["answer"]).strip().upper()
        if letter not in "ABCD" or len(letter) != 1 or len(r["options"]) != 4:
            continue
        idx = "ABCD".index(letter)
        ans = r["options"][idx]
        dist = [o for j, o in enumerate(r["options"]) if j != idx]
        ev, found = find_evidence(r["article"], ans, r["question"])
        yield UnifiedRecord(
            id=f"race_{r.get('example_id', i)}", source="race", context=r["article"], question=r["question"],
            answer=ans, evidence=ev, qtype="mcq", options=list(r["options"]), correct_idx=idx,
            distractors=dist, group=f"race_{_gid(r['article'])}")


def from_eduqg_local(rows: Iterable[dict], mapping: dict[str, str]) -> Iterator[UnifiedRecord]:
    """EduQG (or any similar MCQ file) with an explicit mapping, e.g.
    {'context':'passage','question':'question','answer':'correct','distractors':'wrong_options'}.
    'bloom' may be mapped ONLY if you verified the file really has Bloom labels; those rows
    are then tagged bloom_source='human' only if you pass the mapping key 'bloom_is_human': 'yes'.
    """
    for i, r in enumerate(rows):
        for k in ("context", "question", "answer", "distractors"):
            if k not in mapping:
                raise KeyError(f"mapping must define '{k}'")
        _need(r, [mapping[k] for k in ("context", "question", "answer", "distractors")], "eduqg")
        dist = list(r[mapping["distractors"]])
        ans = r[mapping["answer"]]
        ctx = r[mapping["context"]]
        ev, _ = find_evidence(ctx, ans, r[mapping["question"]])
        bloom, bsrc = None, "none"
        if "bloom" in mapping and r.get(mapping["bloom"]):
            bloom = str(r[mapping["bloom"]]).strip().lower()
            bsrc = "human" if mapping.get("bloom_is_human") == "yes" else "weak"
        yield UnifiedRecord(
            id=f"eduqg_{i}", source="eduqg", context=ctx, question=r[mapping["question"]], answer=ans, evidence=ev,
            qtype="mcq", options=[ans] + dist, correct_idx=0, distractors=dist, bloom=bloom, bloom_source=bsrc,
            group=f"eduqg_{_gid(ctx)}")


def load_hf(source: str, split: str, max_rows: int | None = None, **kw):
    """Download via `datasets` (needs Hugging Face access; not available in every sandbox)."""
    from datasets import load_dataset
    ids = {"squad": ("rajpurkar/squad", None), "sciq": ("allenai/sciq", None), "race": ("ehovy/race", "all")}
    name, cfg = ids[source]
    ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
    if max_rows:
        ds = ds.shuffle(seed=42).select(range(min(max_rows, len(ds))))
    return ds
