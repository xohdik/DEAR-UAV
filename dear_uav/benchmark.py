"""Single-image FP32 forward timing with CUDA events."""
import argparse
import gc
import math
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--rt", action="store_true", help="Also benchmark RT-DETR-L")
    args = parser.parse_args()
    import torch
    from torch import nn
    from ultralytics import YOLO, RTDETR
    from .models import Restorer
    from .protocol import read_json, require, sha

    def build(key):
        if key == "DEAR":
            path = args.work / "n960/42_skip_fog.pt"
            require(sha(path) == read_json(path.with_suffix(".done"))["sha256"], path)
            model = Restorer()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
            return model
        folder, cls = ("rt", RTDETR) if key == "RT" else ("detector", YOLO)
        path = args.work / folder / "run/weights/best.pt"
        require(path.is_file(), path)
        return cls(str(path.resolve())).model

    @torch.inference_mode()
    def measure(name):
        parts = {k: build(k).float().eval().cuda() for k in name.split("+")}
        x = torch.rand(1, 3, 800, 800, device="cuda")

        def forward():
            y = parts["DEAR"](x)[0] if "DEAR" in parts else x
            return y if name == "DEAR" else parts[name.split("+")[0]](y)

        flops = []

        def count(layer, inputs, output):
            width = layer.in_features if isinstance(layer, nn.Linear) else (
                layer.in_channels // layer.groups * math.prod(layer.kernel_size))
            flops.append(2 * output.numel() * width)

        hooks = [layer.register_forward_hook(count) for m in parts.values()
                 for layer in m.modules() if isinstance(layer, (nn.Linear, nn.Conv2d))]
        forward()
        for hook in hooks:
            hook.remove()
        for _ in range(29):
            forward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for _ in range(100)]
            for start, stop in pairs:
                start.record()
                forward()
                stop.record()
            torch.cuda.synchronize()
            times.extend(a.elapsed_time(b) for a, b in pairs)
        params = sum(p.numel() for m in parts.values() for p in m.parameters())
        print(name, params, sum(flops) / 1e9, *np.percentile(times, [50, 95]),
              1000 / np.mean(times), torch.cuda.max_memory_allocated() / 2**20, flush=True)

    torch.manual_seed(42)
    print("model params conv_linear_GFLOPs median_ms p95_ms FPS peak_MiB")
    for name in ["DEAR", "YOLO", "YOLO+DEAR"] + (["RT", "RT+DEAR"] if args.rt else []):
        gc.collect()
        torch.cuda.empty_cache()
        measure(name)


if __name__ == "__main__":
    main()
