"""Archive multi-label YOLO predictions at independent AP and event thresholds."""
import argparse
import io
from pathlib import Path

import numpy as np

from .protocol import (ARMS, CONDITIONS, SEEDS, bind, names, read_json, require,
                       sha, write)
from .weather import filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test-dev"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--size", type=int, default=960, choices=(96, 960))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--include-aod", action="store_true")
    args = parser.parse_args()
    import torch
    from .models import Restorer, AOD
    from .vision import detector, inputs, predict, boxes

    split, work = args.split, args.work
    require(split != "test-dev" or (args.size == 960 and args.include_aod),
            "Test-dev requires n960 and --include-aod")
    root = work / "weather" / split
    group = work / f"n{args.size}"
    out = group / (split + ("-aod" if args.include_aod else ""))
    weights = args.detector or work / "detector/run/weights/best.pt"
    det = detector(weights, args.device)
    frozen = sha(weights)
    models = {"input": None}
    hashes = {}
    arms = ARMS + (("aod",) if args.include_aod else ())
    for arm in arms:
        for seed, name in zip(SEEDS, names(arm)):
            path = group / f"{name}.pt"
            done = read_json(group / f"{name}.done")
            cfg = group / f"{seed}_{'aod' if arm == 'aod' else 'dear'}.json"
            hashes[name] = sha(path)
            require(hashes[name] == done["sha256"] and sha(cfg) == done["tag"], name)
            if arm != "aod":
                require(frozen == read_json(cfg)["detector"], "Detector mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            steps = {"aod": 28800, "teacher": 25920}.get(arm, 2880)
            require((state["tag"], state["seed"], state["arm"], state["step"]) ==
                    (done["tag"], seed, arm, steps), name)
            net = AOD() if arm == "aod" else Restorer()
            net.load_state_dict(state["model"])
            models[name] = net.to(args.device).eval().requires_grad_(False)

    index = work / f"{split}.json"
    rows = read_json(index)
    keys = sorted(rows) if split == "test-dev" else read_json(work / "cohorts.json")[split]
    plan = read_json(root / "protocol.json")
    require(plan["ids"] == keys and plan["index"] == sha(index), "Inconsistent weather set")
    files = read_json(root / "manifest.json")
    sources = bind(out / "sources.json", {k: rows[k] for k in keys})
    config = dict(detector=frozen, checkpoints=hashes, sources=sources, split=split,
                  weather=sha(root / "manifest.json"), arms=["input", *arms],
                  code={f: sha(Path(__file__).with_name(f + ".py"))
                        for f in ("predict", "models", "vision", "protocol")})
    bind(out / "protocol.json", config)
    checks = {}
    with torch.no_grad():
        for i, key in enumerate(keys, 1):
            path = out / "predictions" / (Path(key).stem + ".npz")
            stamp = path.with_suffix(".sha")
            if stamp.exists():
                require(sha(path) == stamp.read_text().strip(), path)
            else:
                pack = {}
                for c in CONDITIONS:
                    if c == "clean":
                        src, checksum = args.data / rows[key]["image"], rows[key]["file_sha256"]
                    else:
                        name = filename(key, 3, c)
                        src, checksum = root / name, files[name]
                    x, pad, scale = inputs(src, checksum, args.device)
                    for name, net in models.items():
                        y = x if net is None else (net(x).clamp(0, 1) if name.startswith("aod_")
                                                   else net(x)[0])
                        b, q = predict(det, y, pad)
                        for label, thr in [("ap", .001), ("event", .25)]:
                            pred = boxes(b, q, y, pad, scale, thr)
                            require(np.isfinite(pred).all(), (name, key))
                            pack[f"{c}_{name}_{label}"] = pred
                buf = io.BytesIO()
                np.savez_compressed(buf, **pack)
                write(path, buf.getvalue())
                write(stamp, sha(path).encode())
            checks[path.name] = stamp.read_text().strip()
            if i % 25 == 0:
                print(split, i, "/", len(keys), flush=True)
    bind(out / "inference.json", dict(files=checks, sources=sources, protocol=sha(out / "protocol.json")))
    print(out, len(keys) * len(models) * len(CONDITIONS), "inference inputs")


if __name__ == "__main__":
    main()
