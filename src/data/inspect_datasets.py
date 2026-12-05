"""Print the REAL fields, sizes and one example for each dataset (run this before unify).

  python -m src.data.inspect_datasets            # squad, sciq, race via Hugging Face
  python -m src.data.inspect_datasets --local data/raw/eduqg.jsonl
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from src.data import loaders


def show(name: str, rows, n_examples: int = 1):
    print(f"\n===== {name} =====")
    print("rows:", len(rows))
    first = rows[0]
    print("fields:", {k: type(v).__name__ for k, v in first.items()})
    for i in range(min(n_examples, len(rows))):
        ex = {k: (v[:200] + "...") if isinstance(v, str) and len(v) > 200 else v for k, v in rows[i].items()}
        print(json.dumps(ex, indent=2, ensure_ascii=False, default=str))
    print("license note:", loaders.LICENSES.get(name.split(":")[0], "see dataset card"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=None, help="local JSON/JSONL file to inspect (e.g. EduQG)")
    ap.add_argument("--sources", nargs="+", default=["squad", "sciq", "race"])
    args = ap.parse_args()
    if args.local:
        p = Path(args.local)
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.suffix == ".jsonl" else json.loads(p.read_text())
        show(f"local:{p.name}", rows)
        keys = {k.lower() for k in rows[0]}
        print("\nBloom-like field present?", any("bloom" in k or "cognitive" in k for k in keys),
              "(verify by reading the dataset card; do NOT assume)")
        return
    for s in args.sources:
        try:
            ds = loaders.load_hf(s, "train", max_rows=200)
            show(s, [ds[i] for i in range(len(ds))])
        except Exception as e:  # noqa: BLE001
            print(f"\n[{s}] could not be loaded: {e}")


if __name__ == "__main__":
    main()
