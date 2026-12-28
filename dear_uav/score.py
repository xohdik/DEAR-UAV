"""Score archived predictions and recompute AP on paired source resamples."""
import argparse
import csv
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .metrics import EVENTS, events, intervals, match, pooled, primary
from .protocol import (ARMS, CLASSES, CONDITIONS, WEATHER, bind, names, read_json,
                       require, sha, write)

# Read-only in forked workers. Avoid copying the entire prediction archive per job.
_STATS = {}
_DRAWS = None


def average_precision(job, sample):
    from ultralytics.utils.metrics import ap_per_class
    arrays = [np.concatenate(v) for v in zip(*(_STATS[job][i] for i in sample))]
    ap, ids = ap_per_class(*arrays, plot=False, names=dict(enumerate(CLASSES)))[5:7]
    require(ap.shape == (10, 10) and list(ids) == list(range(10)) and np.isfinite(ap).all(),
            f"Missing class or invalid AP for {job}")
    return 100 * ap


def bootstrap(task):
    out, c, model = task
    values = np.empty(len(_DRAWS))
    for i, draw in enumerate(_DRAWS):
        values[i] = average_precision((c, model), draw).mean()
        if (i + 1) % 500 == 0:
            print(c, model, i + 1, "/", len(values), flush=True)
    np.save(out / f"boot_{c}_{model}.npy", values)
    return c, model


def collect(root, rows, checks, jobs):
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou
    matcher = SimpleNamespace(iouv=torch.linspace(.5, .95, 10))
    _STATS.clear()
    _STATS.update({job: [] for job in jobs})
    data = {f"{c}_{m}": np.zeros((len(rows), 5), np.int64) for c, m in jobs}
    for i, key in enumerate(sorted(rows)):
        path = root / "predictions" / (Path(key).stem + ".npz")
        require(sha(path) == checks[path.name], key)
        gt = np.asarray(rows[key]["targets"], int).reshape(-1, 9)
        small = gt[:, 3] * gt[:, 4] < 1024
        t = torch.tensor(gt[:, 1:5], dtype=torch.float32)
        t[:, 2:] += t[:, :2]
        y = torch.tensor(gt[:, 6] - 1, dtype=torch.float32)
        with np.load(path, allow_pickle=False) as z:
            require(len(z.files) == 2 * len(jobs), key)
            for c, m in jobs:  # Clean first, untreated first within every condition.
                v = z[f"{c}_{m}_ap"]
                e = z[f"{c}_{m}_event"]
                p = torch.tensor(v, dtype=torch.float32)
                tp = BaseValidator.match_predictions(matcher, p[:, 5], y, box_iou(t, p[:, :4]))
                _STATS[c, m].append((tp.numpy(), v[:, 4].copy(), v[:, 5].copy(), y.numpy()))
                hit = match(gt, e)
                u = len(e) - hit.sum()
                if m == "input":
                    old, u0 = hit, u
                    if c == "clean":
                        clean = hit
                data[f"{c}_{m}"][i] = events(clean, old, hit, small, u - u0)
        if (i + 1) % 100 == 0:
            print("Matched", i + 1, "/", len(rows), flush=True)
    return data


def tables(out, jobs, arms, data, n):
    values = {}
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("view condition model class AP50 AP75 mAP".split())
        for c, m in jobs:
            ap = average_precision((c, m), range(n))
            values[c, m] = ap.mean()
            for label, v in zip(("all",) + CLASSES, [ap.mean(0), *ap]):
                writer.writerow(["main", c, m, label, v[0], v[5], v.mean()])
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", *CONDITIONS, "weather", *EVENTS, "clean_lost"])
        for arm in arms:
            a = np.array([[values[c, m] for c in CONDITIONS] for m in names(arm)])
            lost = np.mean([data[f"clean_{m}"][:, 1].sum() for m in names(arm)])
            writer.writerow([arm, *a.mean(0), a[:, 1:].mean(), *pooled(data, arm).sum(0), lost])
            print(arm, "weather mAP (%)", round(a[:, 1:].mean(), 6), flush=True)
    with (out / "counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["baseline", "metric", "delta", "lo95", "hi95"])
        for arm in arms:
            if arm != "skip_fog":
                diff = pooled(data, "skip_fog") - pooled(data, arm)
                for row in intervals(diff, _DRAWS):
                    writer.writerow([arm, *row])


def main():
    global _DRAWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--draws", type=Path, help="Reuse a paired draws.npy in sorted source order")
    parser.add_argument("--resamples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import torch
    import ultralytics
    require(ultralytics.__version__ == "8.3.161", "Use the pinned evaluator")
    torch.set_num_threads(1)
    root, out = args.run, args.out
    run = read_json(root / "inference.json")
    rows = read_json(root / "sources.json")
    require(sha(root / "sources.json") == run["sources"], "Source manifest mismatch")
    n = len(rows)
    require(len({r["rgb_sha256"] for r in rows.values()}) == n, "Duplicate RGB groups")
    checks = {Path(k).name: h for k, h in run["files"].items()}
    require(len(checks) == len(run["files"]) == n, "Prediction inventory mismatch")
    if (root / "protocol.json").exists():
        require(sha(root / "protocol.json") == run["protocol"], "Protocol mismatch")
        arms = read_json(root / "protocol.json")["arms"]
        require(arms in (["input", *ARMS], ["input", *ARMS, "aod"]), arms)
    else:
        # Original Phase 8D.3 archive has a separate frozen protocol.
        require(n == 1610 and run["protocol"] ==
                "80d5a8426b97704f21d104265516e635047d2c21d8df13750ae3da6bedad20f9",
                "Unknown inference format")
        arms = ["input", *ARMS, "aod"]
    jobs = [(c, m) for c in CONDITIONS for arm in arms for m in names(arm)]
    r = args.resamples
    require(r > 0 and args.workers >= 1, "Invalid workers or resamples")
    if args.draws:
        _DRAWS = np.load(args.draws, allow_pickle=False)
    else:
        _DRAWS = np.random.default_rng(args.seed).integers(0, n, size=(r, n))
    require(_DRAWS.shape == (r, n) and _DRAWS.dtype.kind in "iu"
            and _DRAWS.min() >= 0 and _DRAWS.max() < n, "Invalid source draws")
    out.mkdir(parents=True, exist_ok=False)
    bind(out / "protocol.json", dict(inference=sha(root / "inference.json"), ids=sorted(rows),
                                     resamples=r, seed=None if args.draws else args.seed,
                                     scorer=sha(__file__), metrics=sha(Path(__file__).with_name("metrics.py"))))
    np.save(out / "draws.npy", _DRAWS)
    data = collect(root, rows, checks, jobs)
    np.savez_compressed(out / "events.npz", **data)
    tables(out, jobs, arms, data, n)
    tasks = [(out, c, m) for c in WEATHER for arm in ("skip_fog", "uniform") for m in names(arm)]
    if args.workers == 1:
        for task in tasks:
            bootstrap(task)
    else:
        with mp.get_context("fork").Pool(min(args.workers, len(tasks))) as pool:
            for done in pool.imap_unordered(bootstrap, tasks):
                print("Finished", *done, flush=True)
    delta = primary(out, r)
    np.save(out / "primary_delta.npy", delta)
    print("DEAR minus uniform 95% CI (pp)", np.percentile(delta, [2.5, 97.5]))
    lines = [f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir())]
    write(out / "SHA256SUMS.txt", "".join(lines).encode())


if __name__ == "__main__":
    main()
