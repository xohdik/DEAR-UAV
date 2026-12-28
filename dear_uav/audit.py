"""Check a Phase 8D.4 score directory without importing the detector stack."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .metrics import intervals, manifest, pooled, primary
from .protocol import WEATHER, names, require, sha


def audit(root):
    checks = dict(manifest(root))
    required = {"primary_delta.npy", "draws.npy", "events.npz", "metrics.csv"}
    required.update(f"boot_{c}_{name}.npy" for c in WEATHER
                    for arm in ("skip_fog", "uniform") for name in names(arm))
    require(required <= checks.keys(), "Incomplete score manifest")
    for filename, checksum in checks.items():
        require(Path(filename).name == filename and sha(root / filename) == checksum, filename)
    draws = np.load(root / "draws.npy", allow_pickle=False)
    r, n = draws.shape
    require(draws.dtype.kind in "iu" and 0 <= draws.min() and draws.max() < n, "Invalid draws")
    delta = primary(root, r)
    np.testing.assert_allclose(delta, np.load(root / "primary_delta.npy", allow_pickle=False),
                               atol=1e-10, rtol=0)
    with (root / "metrics.csv").open(newline="") as stream:
        values = {(a["condition"], a["model"]): float(a["mAP"]) for a in csv.DictReader(stream)
                  if a["view"] == "main" and a["class"] == "all"}
    point = np.mean([values[c, left] - values[c, right] for c in WEATHER
                     for left, right in zip(names("skip_fog"), names("uniform"))])
    print("Verified", len(checks), "files.", n, "sources.", r, "resamples.")
    print("DEAR minus uniform (pp)", point, np.percentile(delta, [2.5, 97.5]))
    with np.load(root / "events.npz", allow_pickle=False) as data:
        diff = pooled(data, "skip_fog") - pooled(data, "uniform")
    require(diff.shape == (n, 5), "Unexpected event dimensions")
    for row in intervals(diff, draws):
        print(*row)
    return point, delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
