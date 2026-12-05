from __future__ import annotations

import os
from pathlib import Path

import yaml

PARAMS_PATH = os.environ.get("PARAMS_PATH", "params.yaml")


def load_params(path: str | os.PathLike = PARAMS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_parent(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
