"""The frozen dev and test split manifests in `memory-agent/splits/` (ids and hashes only).

Copied from rahmansunny071/vellum-assistant-rsi-mem `rsi/eval/splits/` (commit dc18502). Their
personas are pinned: frozen dev personas only ever land in our dev set, frozen test personas only
in our test set.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

SPLITS_DIR = Path(__file__).resolve().parents[2] / "splits"
MANIFESTS = {
    "dev": SPLITS_DIR / "dev-882379d075fbd3be.json",
    "test": SPLITS_DIR / "test-d4f1e285ddaf62a9.json",
}


@cache
def load_manifest(split: str) -> dict:
    return json.loads(MANIFESTS[split].read_text(encoding="utf-8"))


def frozen_personas(split: str) -> frozenset[str]:
    """Persona file names of a frozen split."""
    return frozenset(load_manifest(split)["builds"])
