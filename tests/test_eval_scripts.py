import json
import subprocess
import sys
from pathlib import Path
import pandas as pd
import pytest
from src.evaluation.eval_scorer import regression_metrics
from src.evaluation.agreement import kappa, interpret
from src.evaluation.metrics_qg import rouge_scores, bleu_score, distinct_n

ROOT = Path(__file__).resolve().parents[1]


def test_regression_metrics_perfect_and_constant():
    m = regression_metrics([0, .5, 1], [0, .5, 1])
    assert m["mae"] == 0 and m["pearson"] == pytest.approx(1.0)
    assert regression_metrics([1, 1, 1], [0, .5, 1])["pearson"] is None


def test_kappa():
    assert kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert interpret(0.7) == "substantial"


def test_text_metrics_sanity():
    assert rouge_scores(["what is a cell"], ["what is a cell"])["rougeL"] == pytest.approx(100)
    assert bleu_score(["the cat sat on the mat"], ["the cat sat on the mat"]) == pytest.approx(100)
    assert distinct_n(["a b c", "a b c"], 2) == 0.5


def test_eval_scorer_cli_runs(tmp_path):
    csvp = tmp_path / "sa.csv"
    pd.DataFrame([
        {"ideal_answer": "Hydrogen bonds cause surface tension.", "key_concepts": "hydrogen bonds;surface tension",
         "student_answer": "Hydrogen bonds cause surface tension in water.", "human_score": 5, "max_score": 5},
        {"ideal_answer": "Hydrogen bonds cause surface tension.", "key_concepts": "hydrogen bonds;surface tension",
         "student_answer": "Surface tension exists.", "human_score": 2, "max_score": 5},
        {"ideal_answer": "Hydrogen bonds cause surface tension.", "key_concepts": "hydrogen bonds;surface tension",
         "student_answer": "Bananas are yellow fruit.", "human_score": 0, "max_score": 5},
    ]).to_csv(csvp, index=False)
    out = tmp_path / "o.json"
    r = subprocess.run([sys.executable, "-m", "src.evaluation.eval_scorer", "--data", str(csvp), "--out", str(out), "--no_models"],
                       cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0, r.stderr[-800:]
    rep = json.loads(out.read_text())
    assert rep["rubric_scorer"]["n"] == 3 and rep["rubric_scorer"]["mae"] < 0.5


def test_eval_pipeline_cli_runs_and_exports_human_sheet(tmp_path):
    ctx = open(ROOT / "data/samples/sample_passage.txt").read()
    d = tmp_path / "t.jsonl"
    d.write_text(json.dumps({"group": "g1", "context": ctx}) + "\n")
    out, sheet = tmp_path / "p.json", tmp_path / "sheet.csv"
    r = subprocess.run([sys.executable, "-m", "src.evaluation.eval_pipeline", "--data", str(d), "--n_contexts", "1", "--out", str(out),
                        "--export_human_sheet", str(sheet), "--no_models"],
                       cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0, r.stderr[-800:]
    rep = json.loads(out.read_text())
    assert rep["questions_kept"] > 0 and "caveat" in rep and sheet.exists()
