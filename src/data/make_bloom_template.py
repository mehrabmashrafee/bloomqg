"""Create a CSV for HUMAN Bloom annotation from the unified train/val data.

Samples questions (stratified by source and by weak label so rare levels are not missed),
leaves the `bloom` column empty. Fill it with remember/understand/apply (see docs/annotation_guide.md),
have a second person label ~20% and compute Cohen's kappa (src.evaluation.agreement).

  python -m src.data.make_bloom_template --data data/processed --n 800 --out data/annotations/bloom_to_label.csv
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--out", default="data/annotations/bloom_to_label.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = []
    for sp in ("train", "val"):
        p = Path(args.data) / f"{sp}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"No data in {args.data}; run src.data.unify first.")
    rnd = random.Random(args.seed)
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        buckets.setdefault((r["source"], r.get("bloom") or "none"), []).append(r)
    per = max(1, args.n // len(buckets))
    picked = []
    for k, v in buckets.items():
        rnd.shuffle(v)
        picked += v[:per]
    rnd.shuffle(picked)
    df = pd.DataFrame({"id": [r["id"] for r in picked], "source": [r["source"] for r in picked],
                       "question": [r["question"] for r in picked], "weak_label_hint": [r.get("bloom") or "" for r in picked],
                       "bloom": "", "annotator": "", "bloom_source": "human"})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}. Fill the 'bloom' column by hand. 'weak_label_hint' is only a hint - "
          f"ignoring it avoids biasing your labels.")


if __name__ == "__main__":
    main()
