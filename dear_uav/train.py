"""Fit one restoration seed at a time. Repeating a command resumes its checkpoints."""
import argparse
import copy
import io
from pathlib import Path

from .protocol import (ARMS, SEEDS, TARGETS, WEIGHTS, bind, read_json, require,
                       schedules, sha, write)
from .weather import filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--size", type=int, choices=(96, 960), default=960)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--aod", action="store_true", help="Fit only the adapted MSE baseline")
    args = parser.parse_args()
    import torch
    from .loss import objective
    from .models import AOD, Restorer
    from .vision import detector, inputs

    work = args.work
    root = work / "weather" / "train"
    out = work / f"n{args.size}"
    index = work / "train.json"
    rows = read_json(index)
    ids = read_json(work / "cohorts.json")["train"]
    plan = read_json(root / "protocol.json")
    require(plan["ids"] == ids and plan["index"] == sha(index), "Training manifest changed")
    files = read_json(root / "manifest.json")
    teacher_order, tune_order = schedules(ids, args.size, args.seed)
    weights = args.detector or work / "detector/run/weights/best.pt"
    det = None if args.aod else detector(weights, args.device)
    config = dict(size=args.size, seed=args.seed, aod=args.aod, torch=str(torch.__version__),
                  detector=None if args.aod else sha(weights), weather=sha(root / "manifest.json"),
                  protocol=sha(root / "protocol.json"), weights=WEIGHTS, targets=TARGETS,
                  code={f: sha(Path(__file__).with_name(f + ".py"))
                        for f in ("train", "loss", "models", "vision", "protocol")})
    suffix = "aod" if args.aod else "dear"
    tag = bind(out / f"{args.seed}_{suffix}.json", config)

    def fit(arm, teacher=None):
        first = arm == "teacher"
        torch.manual_seed(args.seed)
        if args.aod:
            net = AOD()
            order = teacher_order + tune_order
        else:
            net = Restorer() if first else copy.deepcopy(teacher)
            order = teacher_order if first else tune_order
        net.to(args.device).train()
        opt = torch.optim.Adam(net.parameters(), lr=1e-4 if first or args.aod else 2e-5)
        stem = f"aod_{args.seed}" if args.aod else f"{args.seed}_{arm}"
        path = out / f"{stem}.pt"
        start = 0
        marker = out / f"{stem}.done"
        if marker.exists():
            require(sha(path) == read_json(marker)["sha256"], f"Modified checkpoint {path}")
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            start = state["step"]
            require(state["tag"] == tag and state["arm"] == arm and 0 <= start <= len(order),
                    f"Incompatible checkpoint {path}")
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            print("Resuming", stem, start, flush=True)
        for i in range(start, len(order)):
            if args.aod and i == len(teacher_order):
                opt = torch.optim.Adam(net.parameters(), lr=2e-5)
            key, level, condition = order[i]
            row = rows[key]
            name = filename(key, level, condition)
            ref, pad, scale = inputs(args.data / row["image"], row["file_sha256"], args.device)
            x, p2, s2 = inputs(root / name, files[name], args.device)
            require((pad, scale) == (p2, s2), name)
            opt.zero_grad(set_to_none=True)
            if args.aod:
                loss = torch.nn.functional.mse_loss(net(x), ref)
            else:
                loss = objective(net, det, ref, x, pad, scale, row, arm, condition)
            require(torch.isfinite(loss).item(), (stem, i, "Nonfinite loss"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if (i + 1) % 288 == 0 or i + 1 == len(order):
                require(all(torch.isfinite(p).all().item() for p in net.parameters()), stem)
                buf = io.BytesIO()
                torch.save(dict(step=i + 1, arm=arm, seed=args.seed, tag=tag,
                                model=net.state_dict(), optimizer=opt.state_dict()), buf)
                write(path, buf.getvalue())
                print(stem, i + 1, "/", len(order), "loss", loss.item(), flush=True)
        bind(marker, dict(sha256=sha(path), tag=tag))
        return net

    if args.aod:
        fit("aod")
    else:
        teacher = fit("teacher")
        for arm in ARMS[1:]:
            fit(arm, teacher)
        require(not det.training and all(p.grad is None for p in det.parameters()), "Detector gradients")
        require(sha(weights) == config["detector"], "Detector file changed")


if __name__ == "__main__":
    main()
