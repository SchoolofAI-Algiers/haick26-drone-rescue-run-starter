"""Export a training vector as a standalone V2 agent folder."""
from pathlib import Path
from shutil import copyfile
import numpy as np
import json

def export(folder, weights):
    folder = Path(folder)
    dest = folder / "best_weights"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("agent.py", "helpers.py"):
        copyfile(Path("baseline") / name, folder / name)
    data = np.asarray(weights, dtype="<f8")
    if data.shape != (17,) or not np.isfinite(data).all():
        raise ValueError("Expected 17 finite parameters")
    data.tofile(dest / "model.bin")
    meta = {"dtype": "<f8", "route": 6, "flight": 11}
    (dest / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
