"""Generate reproducible EXAMPLE outputs with whatever components are available.

Writes reports/examples/*.json|md. The components used are recorded INSIDE each file, so an example
produced by rule-based baselines can never be mistaken for output of a fine-tuned model.
  python scripts/make_examples.py [--no_models]
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import Pipeline
from src.evaluation.mcq_eval import evaluate_mcq
from src.evaluation.scorer import SubjectiveScorer
from src.evaluation.feedback import make_feedback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_models", action="store_true")
    args = ap.parse_args()
    out = ROOT / "reports" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "data" / "samples" / "sample_passage.txt").read_text()
    pipe = Pipeline(use_models=not args.no_models)
    comps = [c.label() for c in pipe.components()]
    gen = {}
    for qtype, bloom in [("mcq", "remember"), ("subjective", "understand"), ("subjective", "apply")]:
        rep = pipe.generate(text, bloom, qtype, 3)
        gen[f"{qtype}_{bloom}"] = {"items": [i.to_dict() for i in rep.items], "rejected": dict(rep.rejected), "warnings": rep.warnings}
    (out / "example_generated_questions.json").write_text(json.dumps({"components_used": comps, "results": gen}, indent=2))

    # evaluation examples
    sc = SubjectiveScorer(pipe.embedder, pipe.nli)
    ex = []
    item = gen["subjective_understand"]["items"][0] if gen["subjective_understand"]["items"] else None
    if item:
        ideal = item["explanation"].replace("Ideal answer (from the passage): ", "")
        answers = {
            "strong": ideal,
            "partial": " ".join(ideal.split()[:6]) + ".",
            "off_topic": "The stock market closed higher on Tuesday after strong earnings reports.",
        }
        for tag, a in answers.items():
            r = sc.score(a, ideal, item["key_concepts"])
            ex.append({"label": tag, "question": item["question"], "student_answer": a, "marks": r.marks, "max": r.max_marks,
                       "covered": r.covered, "partial": r.partial, "missing": r.missing,
                       "incorrect_claims": [c.sentence for c in r.incorrect_claims], "feedback": make_feedback(r, ideal)})
    mcq = gen["mcq_remember"]["items"]
    mcq_ex = []
    if mcq:
        from src.schema import GeneratedItem
        it = GeneratedItem(**{k: v for k, v in mcq[0].items()})
        for idx in (it.correct_idx, (it.correct_idx + 1) % 4):
            r = evaluate_mcq(it, idx)
            mcq_ex.append({"selected": r.selected, "correct": r.correct, "score": r.score, "feedback": r.feedback})
    (out / "example_evaluation_results.json").write_text(json.dumps(
        {"components_used": comps, "subjective_examples": ex, "mcq_examples": mcq_ex,
         "note": "Illustrative runs of the implemented scorer. NOT a validation of scoring accuracy."}, indent=2))
    print("wrote", [p.name for p in out.iterdir()])


if __name__ == "__main__":
    main()
