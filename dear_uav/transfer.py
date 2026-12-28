"""Evaluate n960 uniform and DEAR checkpoints through RT-DETR-L on validation."""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .detector import label_text
from .protocol import CLASSES, CONDITIONS, SEEDS, read_json, require, sha
from .weather import filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--rt", type=Path)
    parser.add_argument("--settings", type=Path, help="Optional original RT clean_metrics.json")
    args = parser.parse_args()
    import torch
    from ultralytics import RTDETR
    from .models import Restorer

    work = args.work.resolve()
    weights = args.rt or work / "rt/run/weights/best.pt"
    require(weights.is_file(), weights)
    model = RTDETR(str(weights.resolve()))
    require(tuple(model.names.values()) == CLASSES, "RT class order")
    options = dict(imgsz=800, batch=2, conf=.001, max_det=600, half=False, split="val")
    if args.settings:
        options = read_json(args.settings)["settings"]
        for key in ("data", "project", "name", "validator", "device", "workers", "plots", "verbose"):
            options.pop(key, None)
    models = {"input": None}
    for seed in SEEDS:
        for arm in ("uniform", "skip_fog"):
            name = f"{seed}_{arm}"
            path = work / "n960" / f"{name}.pt"
            require(sha(path) == read_json(path.with_suffix(".done"))["sha256"], path)
            state = torch.load(path, map_location="cpu", weights_only=True)
            require((state["arm"], state["seed"], state["step"]) == (arm, seed, 2880), name)
            net = Restorer()
            net.load_state_dict(state["model"])
            models[name] = net.cuda().eval().requires_grad_(False)
    ids = read_json(work / "cohorts.json")["val"]
    rows = read_json(work / "val.json")
    expected = sum(len(rows[k]["targets"]) for k in ids)
    weather = work / "weather/val"
    files = read_json(weather / "manifest.json")

    class Validator(model.task_map["detect"]["validator"]):
        def preprocess(self, batch):
            batch = super().preprocess(batch)
            if active is not None:
                batch["img"] = active(batch["img"])[0]
            return batch

        def get_stats(self):
            count = sum(len(r["cls"]) for r in self.dataloader.dataset.labels)
            require(self.seen == len(ids) == 454 and count == expected, "RT coverage mismatch")
            return super().get_stats()

    scores = {}
    for c in CONDITIONS:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            root = Path(tmp)
            images, labels = root / "images/val", root / "labels/val"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for k in ids:
                row = rows[k]
                if c == "clean":
                    pic, checksum = args.data / row["image"], row["file_sha256"]
                else:
                    name = filename(k, 3, c)
                    pic, checksum = weather / name, files[name]
                require(sha(pic) == checksum, pic)
                shutil.copyfile(pic, images / pic.name)
                (labels / (pic.stem + ".txt")).write_text(label_text(row, precision=9))
            spec = root / "data.yaml"
            spec.write_text(json.dumps(dict(path=tmp, train="images/val", val="images/val",
                                            names=list(CLASSES))))
            for name, active in models.items():
                result = model.val(validator=Validator, data=str(spec), device=0, workers=0,
                                   project=tmp, name=name, plots=False, verbose=False, **options)
                ap = np.asarray(result.box.all_ap)
                require(ap.shape == (10, 10) and np.isfinite(ap).all(), name)
                scores[c, name] = ap.mean() * 100
                print(c, name, scores[c, name], flush=True)
    with (work / "transfer.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", *CONDITIONS, "weather"])
        for name in models:
            values = [scores[c, name] for c in CONDITIONS]
            writer.writerow([name, *values, np.mean(values[1:])])


if __name__ == "__main__":
    main()
