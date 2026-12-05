"""Leak-free splitting: all questions from one passage/document land in the same split."""
from __future__ import annotations
import random
from collections import defaultdict

from src.schema import UnifiedRecord


def group_split(records: list[UnifiedRecord], ratios=(0.8, 0.1, 0.1), seed: int = 42) -> dict[str, list[UnifiedRecord]]:
    """Split by ``record.group`` (passage) within each source so sources stay balanced."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    by_source: dict[str, dict[str, list[UnifiedRecord]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_source[r.source][r.group or r.id].append(r)
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for src, groups in by_source.items():
        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(keys)
        n_train = int(round(ratios[0] * n)) if n > 2 else max(n - 2, 1)
        n_val = int(round(ratios[1] * n)) if n > 2 else (1 if n == 2 else 0)
        for i, k in enumerate(keys):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            for r in groups[k]:
                r.split = split
                out[split].append(r)
    return out


def assert_no_group_leakage(splits: dict[str, list[UnifiedRecord]]) -> None:
    seen: dict[str, str] = {}
    for name, recs in splits.items():
        for r in recs:
            g = r.group or r.id
            if g in seen and seen[g] != name:
                raise AssertionError(f"group {g} appears in both {seen[g]} and {name}")
            seen[g] = name
