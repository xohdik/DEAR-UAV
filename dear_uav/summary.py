"""Audit published aggregates and replay paired validation event intervals."""
import csv
from pathlib import Path

import numpy as np

from .protocol import SEEDS, WEATHER, require

ROOT = Path(__file__).resolve().parents[1] / "results"
EVENTS = ("rec", "lost", "net", "small_net", "extra_U")


def read(name):
    with (ROOT / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b, tol=1e-5):
    require(abs(float(a) - float(b)) < tol, f"Unexpected difference: {a} vs {b}")


def main():
    test = {r["arm"]: r for r in read("testdev")}
    scale = read("scale")
    transfer = read("rt_transfer_960")
    require(len(test) == 7 and len(scale) == 30 and len(transfer) == 7, "Table size")
    for r in list(test.values()) + scale + transfer:
        close(np.mean([float(r[c]) for c in WEATHER]), r["weather"])
        if "net" in r:
            close(float(r["rec"]) - float(r["lost"]), r["net"], .011)

    dear, uniform = test["skip_fog"], test["uniform"]
    for row in read("testdev_ap_contrasts"):
        paired = [float(row[f"seed{s}"]) for s in SEEDS]
        delta = float(dear["weather"]) - float(test[row["reference"]]["weather"])
        close(delta, row["mean_pp"], 2e-6)
        close(np.mean(paired), row["mean_pp"], .000055)
        print(f"Test-dev DEAR minus {row['reference']:8s} {delta:+.6f} pp")
    primary, = read("testdev_primary")
    require([int(primary[k]) for k in ("sources", "seeds", "conditions", "bootstrap_draws",
                                       "completed_jobs")] == [1610, 3, 3, 3000, 18], "Protocol")
    close(float(dear["weather"]) - float(uniform["weather"]), primary["mean_pp"], 1e-8)
    require(float(primary["lower95_pp"]) < float(primary["mean_pp"]) < float(primary["upper95_pp"]),
            "Invalid primary interval")
    print("Reported test-dev 95% interval (pp)", primary["lower95_pp"], primary["upper95_pp"])
    for row in read("testdev_events"):
        key = row["event"]
        close(float(dear[key]) - float(uniform[key]), row["mean"], .011)
        require(float(row["lower95"]) < float(row["mean"]) < float(row["upper95"]), key)

    for table, label in [(scale, "YOLO validation, n960"), (transfer, "RT-DETR validation, n960")]:
        def values(arm):
            rows = [r for r in table if r.get("n", "960") == "960" and r["arm"] == arm]
            require(sorted(int(r["seed"]) for r in rows) == list(SEEDS), arm)
            return np.array([[float(r[k]) for k in ("weather",) + EVENTS if k in r]
                             for r in sorted(rows, key=lambda r: int(r["seed"]))])

        delta = (values("skip_fog") - values("uniform")).mean(0)
        print(label, f"DEAR minus uniform {delta[0]:+.6f} pp")
        if table is scale:
            expected = delta[1:]
    data = np.loadtxt(ROOT / "validation_paired_sums.csv", delimiter=",", skiprows=1) / len(SEEDS)
    require(data.shape == (454, 5), "Validation shape")
    np.testing.assert_allclose(data.sum(axis=0), expected)
    counts = np.random.default_rng(42).multinomial(454, np.full(454, 1 / 454), size=3000)
    ci = np.percentile(counts @ data, [2.5, 97.5], axis=0)
    print("Recomputed YOLO validation paired counts and 95% intervals")
    for key, estimate, (lo, hi) in zip(EVENTS, expected, ci.T):
        print(f"{key:10s} {estimate:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    params = {r["model"]: int(r["params"]) for r in read("forward_cost")}
    for detector in ("YOLO", "RT"):
        require(params[detector + "+DEAR"] - params[detector] == params["DEAR"] == 13060,
                "Inconsistent parameter counts")


if __name__ == "__main__":
    main()
