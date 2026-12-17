"""Load the deterministic public seed splits from configs/splits.yaml.
 
A split is a list of (seed, difficulty) pairs in a fixed order:
easy first, then medium, then hard, each in ascending seed order.
"""

from __future__ import annotations
from pathlib import Path
import yaml

DIFFICULTIES = ("easy", "medium", "hard")
SPLIT_NAMES = ("train", "val")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"

def load_split(name: str, difficulty: str | None = None, config_path: Path | str | None = None) -> list[tuple[int, str]]:
    """Return [(seed, difficulty), ...] for a split ("train" or "val").
 
    difficulty: optional filter ("easy", "medium" or "hard"), useful for
    curriculum training on easy maps first.
    """

    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}; choose from {SPLIT_NAMES}.")
    if difficulty is not None and difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r}; choose from {DIFFICULTIES}.")

    path = Path(config_path) if config_path else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))[name]

    pairs: list[tuple[int, str]] = []
    for diff in DIFFICULTIES:
        if difficulty is not None and diff != difficulty:
            continue
        block = cfg[diff]
        start, count = int(block["start"]), int(block["count"])
        pairs.extend((seed, diff) for seed in range(start, start + count))

    return pairs
