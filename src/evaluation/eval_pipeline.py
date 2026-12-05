"""Evaluate the END-TO-END pipeline on held-out passages (no human needed for these automatic metrics).

For N test contexts it generates questions and reports:
  * acceptance rate of the quality gate and rejection reasons
  * answerability (round-trip QA token-F1) - mean
  * Bloom agreement rate (requested vs predicted) with the classifier's mean confidence
  * MCQ: distractor statistics - duplicate rate, rate of options flagged 'may be correct', mean valid distractors
Human evaluation (relevance / correctness / grammar) uses the sheet produced by --export_human_sheet.

  python -m src.evaluation.eval_pipeline --data data/processed/test.jsonl --n_contexts 100 --out reports/pipeline_eval.json
"""
from __future__ import annotations
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n_contexts", type=int, default=100)
    ap.add_argument("--per_context", type=int, default=2)
    ap.add_argument("--out", default="reports/pipeline_eval.json")
    ap.add_argument("--export_human_sheet", default="reports/human_eval_sheet.csv")
    ap.add_argument("--no_models", action="store_true")
    ap.add_argument("--zero_shot", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    ctxs = list({r["group"]: r["context"] for r in rows}.values())
    random.Random(args.seed).shuffle(ctxs)
    ctxs = ctxs[:args.n_contexts]
    pipe = Pipeline(use_models=not args.no_models, allow_zero_shot=args.zero_shot)
    stats = Counter()
    ans, conf, sheet = [], [], []
    for qtype in ("subjective", "mcq"):
        for bloom in ("remember", "understand", "apply"):
            for ctx in ctxs:
                rep = pipe.generate(ctx, bloom, qtype, args.per_context)
                key = f"{qtype}/{bloom}"
                stats[key + ":asked"] += args.per_context
                stats[key + ":kept"] += len(rep.items)
                stats["rejected:" + qtype] += sum(rep.rejected.values())
                for it in rep.items:
                    ans.append(it.answerability or 0); conf.append(it.bloom_confidence or 0)
                    stats[key + ":bloom_match"] += int(bool(it.bloom_match))
                    if qtype == "mcq":
                        stats["mcq:n"] += 1
                        stats["mcq:dup_options"] += int(len({o.lower() for o in it.options}) != len(it.options))
                        stats["mcq:flag_may_be_correct"] += int("distractor_may_be_correct" in it.flags)
                    sheet.append({"id": len(sheet), "qtype": qtype, "requested_bloom": bloom, "context": ctx[:600],
                                  "question": it.question, "answer": it.answer, "options": " | ".join(it.options),
                                  "relevance_1to5": "", "correctness_1to5": "", "grammar_1to5": "", "rater": ""})
    kept = sum(v for k, v in stats.items() if k.endswith(":kept"))
    asked = sum(v for k, v in stats.items() if k.endswith(":asked"))
    report = {
        "components": [c.label() for c in pipe.components()],
        "n_contexts": len(ctxs), "questions_asked": asked, "questions_kept": kept,
        "acceptance_rate": kept / asked if asked else None,
        "mean_answerability": sum(ans) / len(ans) if ans else None,
        "mean_bloom_confidence": sum(conf) / len(conf) if conf else None,
        "bloom_match_rate": sum(v for k, v in stats.items() if k.endswith(":bloom_match")) / kept if kept else None,
        "mcq_duplicate_option_rate": stats["mcq:dup_options"] / stats["mcq:n"] if stats["mcq:n"] else None,
        "mcq_flagged_may_be_correct_rate": stats["mcq:flag_may_be_correct"] / stats["mcq:n"] if stats["mcq:n"] else None,
        "raw_counts": dict(stats),
        "caveat": ("If components include 'rule-based baseline' for both generator and Bloom classifier, "
                   "the Bloom match rate is circular and must not be reported as evidence of Bloom control."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    if sheet:
        with open(args.export_human_sheet, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sheet[0].keys())); w.writeheader(); w.writerows(sheet)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
