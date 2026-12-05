"""Load configs/config.yaml and resolve project-root-relative paths."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(rel: str) -> Path:
    """Resolve a project-relative path."""
    return PROJECT_ROOT / rel
