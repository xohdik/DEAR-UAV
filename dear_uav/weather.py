"""Generate paired weather PNGs with per-source resume and verification."""
import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .protocol import WEATHER, bind, digest, read_json, require, sha, write

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def variants(key, image, depth):
    w, h = image.size
    rgb = np.asarray(image, dtype=np.float32)
    lo, hi = np.percentile(depth, [2, 98])
    require(depth.shape == (h, w) and np.isfinite(depth).all() and hi - lo > 1e-6, key)
    far = 1 - np.clip((depth - lo) / (hi - lo), 0, 1)
    mask = Image.new("L", image.size)
    pen = ImageDraw.Draw(mask)
    rng = random.Random(f"42/{key}")
    count, previous = max(1, w * h // 1350), 0
    for level, (density, beta) in enumerate([(1, .35), (2, .75), (4, 1.25)], 1):
        for _ in range(previous, count * density):
            x, y = rng.randrange(w), rng.randrange(h)
            pen.line((x, y, x - 4, y + 17), fill=rng.randint(40, 130), width=1)
        previous = count * density
        layer = Image.new("RGB", image.size, (210, 220, 235))
        yield "rain", level, Image.composite(layer, image, mask.filter(ImageFilter.GaussianBlur(.65)))
        t = np.exp(-beta * (.2 + .8 * far))[:, :, None]
        yield "fog", level, Image.fromarray(np.rint(rgb * t + 235 * (1 - t)).astype("uint8"))
        gen = np.random.default_rng(int(digest(f"{key}/{level}/42".encode())[:16], 16))
        signal = (rgb / 255) ** 2.2 / (2 ** level)
        noisy = (gen.poisson(2000 * signal) + gen.normal(0, 2, signal.shape)) / 2000
        night = np.rint(255 * np.clip(noisy, 0, 1) ** (1 / 2.2))
        yield "lowlight", level, Image.fromarray(night.astype("uint8"))


def depth_estimator(device):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    weights = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    require(sha(weights) == "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
            "Unexpected depth weights")
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    net = AutoModelForDepthEstimation.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True).to(device).eval()

    @torch.inference_mode()
    def estimate(image):
        batch = processor(images=image, return_tensors="pt").to(device)
        depth = net(**batch).predicted_depth
        resized = torch.nn.functional.interpolate(depth[:, None], size=image.size[::-1],
                                                  mode="bilinear", align_corners=False)
        return resized[0, 0].cpu().numpy()

    return estimate


def filename(key, level, condition):
    return f"{condition}/{level}/{Path(key).stem}.png"


def inventory(work, split, keys):
    root = work / "weather" / split
    levels = (1, 2, 3) if split == "train" else (3,)
    files = {}
    for key in keys:
        state = read_json(root / "state" / (Path(key).stem + ".json"))
        expected = {filename(key, level, c) for level in levels for c in WEATHER}
        require(set(state) == expected, key)
        for path, checksum in state.items():
            require(sha(root / path) == checksum, path)
        files.update(state)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "val", "test-dev"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    split = args.split
    root = args.work / "weather" / split
    index = args.work / f"{split}.json"
    rows = read_json(index)
    keys = sorted(rows) if split == "test-dev" else read_json(args.work / "cohorts.json")[split]
    bind(root / "protocol.json", dict(index=sha(index), generator=sha(__file__),
                                     model=MODEL, revision=REVISION, ids=keys))
    estimate = depth_estimator(args.device)
    for i, key in enumerate(keys, 1):
        mark = root / "state" / (Path(key).stem + ".json")
        if not mark.exists():
            raw = (args.data / rows[key]["image"]).read_bytes()
            require(digest(raw) == rows[key]["file_sha256"], key)
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            files = {}
            for c, level, pic in variants(key, image, estimate(image)):
                if split != "train" and level != 3:
                    continue
                name = filename(key, level, c)
                buffer = io.BytesIO()
                pic.save(buffer, format="PNG", compress_level=2)
                write(root / name, buffer.getvalue())
                files[name] = digest(buffer.getvalue())
            bind(mark, files)
        if i % 25 == 0:
            print(split, i, "/", len(keys), flush=True)
    files = inventory(args.work, split, keys)
    print("Verified", len(files), "PNGs", bind(root / "manifest.json", files))


if __name__ == "__main__":
    main()
