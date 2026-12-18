"""Package only the four runtime files. Defaults to the selected baseline."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import json
import numpy as np

FILES = ("agent.py", "best_weights/model.bin", "best_weights/config.json", "helpers.py")

def package(folder, output):
    files = {name: (folder / name).read_bytes() for name in FILES}
    meta = json.loads(files[FILES[2]])
    weights = np.frombuffer(files[FILES[1]], dtype=meta["dtype"])
    if (meta["route"], meta["flight"]) != (6,11) or weights.size != 17 or not np.isfinite(weights).all():
        raise ValueError("Invalid model")
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    print(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("baseline"))
    parser.add_argument("--output", type=Path, default=Path("submission.zip"))
    args = parser.parse_args()
    package(args.folder, args.output)
