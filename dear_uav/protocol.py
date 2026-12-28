"""Shared definitions and content checks. No GPU imports."""
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

SEEDS = (42, 123, 456)
WEATHER = ("rain", "fog", "lowlight")
CONDITIONS = ("clean",) + WEATHER
ARMS = ("teacher", "uniform", "skip_fog", "base", "fixed")
CLASSES = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
           "awning-tricycle", "bus", "motor")
WEIGHTS = (0.19911331880175215, 0.5335385502243206, 0.09372124524589634)
TARGETS = (0.005342638528242106, 0.0024674722881371735, 0.025728824263205753)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


def load(path):
    return Path(path).read_text(encoding="utf8")


def read_json(path):
    return json.loads(load(path))


def write(path, data):
    """Replace one complete file on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def bind(path, record):
    data = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    if path.exists():
        require(path.read_bytes() == data, f"Conflicting {path}. Use a fresh directory.")
    else:
        write(path, data)
    return digest(data)


def names(arm):
    if arm == "input":
        return ["input"]
    return [f"aod_{s}" if arm == "aod" else f"{s}_{arm}" for s in SEEDS]


def factor(arm, weather):
    require(weather in WEATHER, weather)
    return {"base": 0., "fixed": 1., "uniform": 2 / 3,
            "skip_fog": float(weather != "fog")}[arm]


def schedules(ids, size, seed):
    """Keep update count and condition order identical in the two size groups."""
    require(len(set(ids)) == len(ids) == 960 and size in (96, 960), "Invalid cohort")
    rng = random.Random(seed)
    donors = ids[:96] * 9
    rng.shuffle(donors)  # Consume this draw for both sizes.
    proxy = dict(zip(ids[96:], donors)) if size == 96 else {}
    rows = [(proxy.get(k, k), level, c) for k in ids for level in (1, 2, 3)
            for c in WEATHER]
    teacher = [rows[i] for _ in range(3) for i in rng.sample(range(len(rows)), len(rows))]
    tune = [(proxy.get(k, k), 3, c) for k in rng.sample(ids, len(ids))
            for c in rng.sample(WEATHER, 3)]
    return teacher, tune
