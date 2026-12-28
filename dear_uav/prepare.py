"""Index official VisDrone DET folders and freeze the restoration cohorts."""
import argparse
import io
import random
import struct
from collections import Counter
from pathlib import Path

from PIL import Image

from .protocol import bind, digest, read_json, require

EXPECTED = {"train": (6471, 343202), "val": (548, 38759), "test-dev": (1610, 75102)}


def parse_labels(data):
    """Preserve original annotation line numbers. Boxes use pixel xywh."""
    seen = set()
    result = {"targets": [], "ignore_metadata": []}
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = tuple(map(int, line.strip().rstrip(",").split(",")))
        x, y, w, h, score, cat, truncation, occlusion = row
        require(score in (0, 1) and 0 <= cat <= 11, f"Invalid annotation {number}")
        if row in seen or w <= 0 or h <= 0:
            continue
        seen.add(row)
        kind = "targets" if score == 1 and 1 <= cat <= 10 else "ignore_metadata"
        result[kind].append([number, *row])
    return result


def index(root, split):
    folder = root / f"VisDrone2019-DET-{split}"
    images = sorted((folder / "images").glob("*.jpg"))
    labels = {p.stem: p for p in (folder / "annotations").glob("*.txt")}
    require(images and set(labels) == {p.stem for p in images}, f"Unpaired files in {folder}")
    records = {}
    for path in images:
        raw = path.read_bytes()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        ann = labels[path.stem].read_bytes()
        key = f"{split}/{path.name}"
        records[key] = dict(image=path.relative_to(root).as_posix(), size=list(image.size),
                            prefix=path.stem.split("_")[0], file_sha256=digest(raw),
                            rgb_sha256=digest(struct.pack(">II", *image.size) + image.tobytes()),
                            annotation_sha256=digest(ann), **parse_labels(ann))
    return records


def cohorts(train, val):
    freq = Counter(r["rgb_sha256"] for group in (train, val) for r in group.values())
    shared = {r["prefix"] for r in train.values()} & {r["prefix"] for r in val.values()}

    def eligible(group):
        return {k for k, r in group.items()
                if freq[r["rgb_sha256"]] == 1 and r["prefix"] not in shared}

    pool, valid = eligible(train), eligible(val)
    require((len(pool), len(valid)) == (6170, 518), "Unexpected split exclusions")
    smoke = sorted(pool, key=lambda k: digest(("pilot-42/" + train[k]["rgb_sha256"]).encode()))[:3]
    pool.difference_update(smoke)
    pilot = sorted(random.Random(2026).sample(sorted(pool), 96))
    added = random.Random(20261227).sample(sorted(pool.difference(pilot)), 864)
    monitor = random.Random(42).sample(sorted(valid), 64)
    ids = pilot + added
    for n, count in [(96, 5613), (960, 50917)]:
        require(sum(len(train[k]["targets"]) for k in ids[:n]) == count, f"Unexpected n{n} targets")
    return {"train": ids, "val": sorted(valid.difference(monitor)), "monitor": monitor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--test-dev", action="store_true", help="Index held-out data separately")
    args = parser.parse_args()
    groups = {}
    for split in (["test-dev"] if args.test_dev else ["train", "val"]):
        rows = index(args.data, split)
        counts = len(rows), sum(len(r["targets"]) for r in rows.values())
        require(counts == EXPECTED[split], (split, counts))
        print(split, *counts, flush=True)
        groups[split] = rows
    if args.test_dev:
        train = read_json(args.work / "train.json")
        known = list(train.values()) + list(read_json(args.work / "val.json").values())
        rgb = {r["rgb_sha256"] for r in rows.values()}
        require(len(rgb) == len(rows) and rgb.isdisjoint(r["rgb_sha256"] for r in known),
                "Test RGB collision")
        require({r["prefix"] for r in rows.values()}.isdisjoint(r["prefix"] for r in train.values()),
                "Test prefix overlap. Review the sensitivity cohort.")
        require(sum(t[3] * t[4] < 1024 for r in rows.values() for t in r["targets"]) == 50816,
                "Unexpected small target count")
    else:
        bind(args.work / "cohorts.json", cohorts(groups["train"], groups["val"]))
    for split, rows in groups.items():
        print(split, bind(args.work / f"{split}.json", rows))


if __name__ == "__main__":
    main()
