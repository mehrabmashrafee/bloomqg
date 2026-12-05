"""Validate the subjective scorer against HUMAN marks, versus simple baselines.

Input CSV columns: question_id, ideal_answer, key_concepts (separated by ';'), student_answer, human_score, max_score
(public sets such as SemEval-2013 Task 7 / Mohler / ASAP-SAS need conversion into this layout; the key_concepts
column can be left empty, in which case concepts are extracted from the ideal answer.)

Reports Pearson, Spearman, MAE, RMSE for: (a) our rubric scorer, (b) similarity-only baseline,
(c) concept-coverage-only (no NLI penalty). Scores are normalised to [0,1] before comparison.

  python -m src.evaluation.eval_scorer --data data/annotations/short_answers.csv --out reports/scorer_eval.json
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.evaluation.scorer import SubjectiveScorer
from src.processing.concepts import extract_key_concepts
from src.validation.embeddings import Embedder
from src.validation.nli import NLIModel


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    out = {"n": int(len(y_true)), "mae": float(np.mean(np.abs(y_true - y_pred))),
           "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2)))}
    if len(y_true) > 2 and y_true.std() > 0 and y_pred.std() > 0:
        out["pearson"] = float(pearsonr(y_true, y_pred)[0])
        out["spearman"] = float(spearmanr(y_true, y_pred)[0])
    else:
        out["pearson"] = out["spearman"] = None      # undefined for constant input
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="reports/scorer_eval.json")
    ap.add_argument("--no_models", action="store_true", help="use offline fallbacks instead of SBERT/NLI")
    args = ap.parse_args()
    df = pd.read_csv(args.data).dropna(subset=["ideal_answer", "student_answer", "human_score"])
    emb, nli = Embedder(use_model=not args.no_models), NLIModel(use_model=not args.no_models)
    scorer = SubjectiveScorer(emb, nli)
    human, ours, sim_only, cov_only = [], [], [], []
    for _, r in df.iterrows():
        mx = float(r.get("max_score", 5))
        kc = [k.strip() for k in str(r.get("key_concepts", "")).split(";") if k.strip() and k.strip().lower() != "nan"] \
            or extract_key_concepts(r["ideal_answer"], 4)
        res = scorer.score(str(r["student_answer"]), r["ideal_answer"], kc)
        human.append(float(r["human_score"]) / mx)
        ours.append(res.marks / res.max_marks)
        cov_only.append(res.concept_coverage)
        sim_only.append(max(0.0, emb.similarity(str(r["student_answer"]), r["ideal_answer"])))
    report = {"components": {"embedder": emb.status.label(), "nli": nli.status.label()},
              "rubric_scorer": regression_metrics(human, ours),
              "baseline_similarity_only": regression_metrics(human, sim_only),
              "ablation_coverage_only(no NLI penalty)": regression_metrics(human, cov_only)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
