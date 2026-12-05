"""Build the unified dataset: load -> validate -> weak-label -> leak-free split -> JSONL + stats.

Usage (needs Hugging Face access, e.g. Colab/Kaggle):
  python -m src.data.unify --sources squad sciq race --max_per_source 20000 --out data/processed

Optional local EduQG file (JSON/JSONL) with explicit field mapping:
  python -m src.data.unify --sources sciq --eduqg_file data/raw/eduqg.jsonl \
      --eduqg_map '{"context":"passage","question":"question","answer":"answer","distractors":"distractors"}'
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

from src.schema import UnifiedRecord
from src.data import loaders
from src.data.splits import group_split, assert_no_group_leakage
from src.bloom.heuristic import heuristic_predict
from src.utils.logging_utils import get_logger

log = get_logger("data.unify")

LIMITS = dict(q_min_words=3, q_max_words=60, ans_max_words=15, ctx_max_words=1500)


def passes_filters(r: UnifiedRecord) -> tuple[bool, str]:
    if not r.is_valid():
        return False, "invalid_fields"
    qw, aw, cw = len(r.question.split()), len(r.answer.split()), len(r.context.split())
    if not (LIMITS["q_min_words"] <= qw <= LIMITS["q_max_words"]):
        return False, "question_length"
    if aw > LIMITS["ans_max_words"]:
        return False, "answer_too_long"
    if cw > LIMITS["ctx_max_words"]:
        return False, "context_too_long"
    if r.qtype == "mcq" and len({o.strip().lower() for o in r.options}) != len(r.options):
        return False, "duplicate_options"
    return True, ""


def add_weak_bloom(r: UnifiedRecord) -> None:
    """Assign a WEAK Bloom label only if a cue actually matched (strength >= 0.5)."""
    if r.bloom_source == "human":
        return
    label, strength, _ = heuristic_predict(r.question)
    if strength >= 0.5:
        r.bloom, r.bloom_source = label, "weak"


def build(records: list[UnifiedRecord], seed: int = 42) -> tuple[dict[str, list[UnifiedRecord]], dict]:
    kept, dropped, seen = [], Counter(), set()
    for r in records:
        ok, why = passes_filters(r)
        key = (r.question.strip().lower(), r.group)
        if not ok:
            dropped[why] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            add_weak_bloom(r)
            kept.append(r)
    splits = group_split(kept, seed=seed)
    assert_no_group_leakage(splits)
    stats = {
        "total_loaded": len(records), "kept": len(kept), "dropped": dict(dropped),
        "per_split": {k: len(v) for k, v in splits.items()},
        "per_source": dict(Counter(r.source for r in kept)),
        "per_qtype": dict(Counter(r.qtype for r in kept)),
        "bloom_label_counts(weak/human only)": dict(Counter(r.bloom for r in kept if r.bloom)),
        "bloom_unlabelled": sum(1 for r in kept if not r.bloom),
        "licenses": {s: loaders.LICENSES.get(s, "unknown") for s in {r.source for r in kept}},
        "note": "Bloom labels here are WEAK heuristic labels unless bloom_source == 'human'.",
    }
    return splits, stats


def write_outputs(splits: dict[str, list[UnifiedRecord]], stats: dict, out: str) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["squad", "sciq", "race"], choices=["squad", "sciq", "race"])
    ap.add_argument("--max_per_source", type=int, default=20000)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--eduqg_file", default=None)
    ap.add_argument("--eduqg_map", default=None, help="JSON mapping of unified->file field names")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    conv = {"squad": loaders.from_squad, "sciq": loaders.from_sciq, "race": loaders.from_race}
    splits_to_pull = {"squad": ["train", "validation"], "sciq": ["train", "validation", "test"], "race": ["train", "validation", "test"]}
    records: list[UnifiedRecord] = []
    for s in args.sources:
        per = []
        for sp in splits_to_pull[s]:
            per.extend(conv[s](loaders.load_hf(s, sp, args.max_per_source // len(splits_to_pull[s]) + 1)))
        log.info("%s: %d records converted", s, len(per))
        records.extend(per[:args.max_per_source])
    if args.eduqg_file:
        if not args.eduqg_map:
            raise SystemExit("--eduqg_map is required with --eduqg_file")
        p = Path(args.eduqg_file)
        raw = read_jsonl(str(p)) if p.suffix == ".jsonl" else json.loads(p.read_text())
        eq = list(loaders.from_eduqg_local(raw, json.loads(args.eduqg_map)))
        log.info("eduqg: %d records converted", len(eq))
        records.extend(eq)

    splits, stats = build(records, seed=args.seed)
    write_outputs(splits, stats, args.out)
    log.info("Stats:\n%s", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
