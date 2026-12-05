"""Inter-annotator agreement (Cohen's kappa) for Bloom labels or human quality ratings.

  python -m src.evaluation.agreement --file data/annotations/bloom_double_labeled.csv --a bloom_a --b bloom_b
"""
from __future__ import annotations
import argparse
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def kappa(a, b, weights: str | None = None) -> float:
    """Cohen's kappa. Use weights='quadratic' for ordinal ratings (e.g. 1-5 quality scores)."""
    return float(cohen_kappa_score(a, b, weights=weights))


def interpret(k: float) -> str:
    return ("poor" if k < 0 else "slight" if k < .2 else "fair" if k < .4 else "moderate" if k < .6
            else "substantial" if k < .8 else "almost perfect")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--ordinal", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(args.file).dropna(subset=[args.a, args.b])
    k = kappa(df[args.a], df[args.b], "quadratic" if args.ordinal else None)
    print(f"n={len(df)}  Cohen's kappa={k:.3f} ({interpret(k)})")
