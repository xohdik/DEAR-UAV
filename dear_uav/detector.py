"""Prepare normalized labels and train the clean YOLOv8s reference."""
import argparse
import json
import shutil
from pathlib import Path

from .protocol import CLASSES, read_json, require, sha


def label_text(row, precision=10):
    width, height = row["size"]
    lines = []
    for _, x, y, w, h, _, cat, *_ in row["targets"]:
        coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
        lines.append(str(cat - 1) + " " + " ".join(f"{v:.{precision}f}" for v in coords))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--rt", action="store_true", help="Train RT-DETR-L for transfer")
    args = parser.parse_args()
    from ultralytics import YOLO

    root = args.work.resolve() / ("rt" if args.rt else "detector")
    require(args.pretrained.is_file(), args.pretrained)
    require(not (root / "run").exists(), "Existing detector run. Use a fresh work directory.")
    config = {"path": str(root), "names": list(CLASSES)}
    for split in ("train", "val"):
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        labels.with_suffix(".cache").unlink(missing_ok=True)
        files = []
        for key, row in sorted(read_json(args.work / f"{split}.json").items()):
            source = args.data / row["image"]
            require(sha(source) == row["file_sha256"], key)
            dest = images / Path(key).name
            shutil.copyfile(source, dest)
            (labels / (dest.stem + ".txt")).write_text(label_text(row))
            files.append(str(dest))
        config[split] = split + ".txt"
        (root / config[split]).write_text("\n".join(files) + "\n")
    yaml = root / "data.yaml"
    yaml.write_text(json.dumps(config, indent=2))
    common = dict(data=str(yaml), project=str(root), name="run", device=args.device,
                  epochs=50, imgsz=800, batch=2, lrf=.01, seed=42, amp=False,
                  pretrained=True, max_det=600, rect=False, mosaic=0., close_mosaic=0)
    if args.rt:
        from ultralytics import RTDETR
        model = RTDETR(str(args.pretrained.resolve()))
        require(model.model.model[-1].num_queries == 300, "Expected 300 decoder queries")
        model.train(**common, optimizer="AdamW", lr0=1e-4, patience=51, workers=0,
                    deterministic=False, nbs=16, warmup_epochs=1., warmup_bias_lr=0.,
                    save_period=5, plots=False)
    else:
        model = YOLO(str(args.pretrained.resolve()))
        model.train(**common, optimizer="SGD", lr0=.005, momentum=.937,
                    weight_decay=.0005, workers=2, deterministic=True, patience=12)
    best = root / "run" / "weights" / "best.pt"
    print("Detector", best, sha(best))


if __name__ == "__main__":
    main()
