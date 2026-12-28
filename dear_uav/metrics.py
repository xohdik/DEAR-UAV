"""Source-paired event statistics and bootstrap reduction. NumPy only."""
import numpy as np

from .protocol import SEEDS, WEATHER, names, require

EVENTS = ("rec", "lost", "net", "small_net", "extra_U")


def match(gt, pred):
    """Greedy score-ordered, class-aware one-to-one matching at IoU 0.50."""
    hit = np.zeros(len(gt), dtype=bool)
    pred = pred[pred[:, 4] >= .25]
    if not len(gt) or not len(pred):
        return hit
    p = pred[np.argsort(-pred[:, 4], kind="stable")]
    a = gt[:, 1:3]
    z = a + gt[:, 3:5]
    lo = np.maximum(p[:, None, :2], a)
    hi = np.minimum(p[:, None, 2:4], z)
    inter = np.maximum(hi - lo, 0).prod(2)
    area = (p[:, 2:4] - p[:, :2]).prod(1)
    iou = inter / (area[:, None] + gt[:, 3] * gt[:, 4] - inter)
    iou[p[:, 5, None] != gt[:, 6] - 1] = 0
    for i in np.flatnonzero(iou.max(1) >= .50):
        j = iou[i].argmax()
        if iou[i, j] >= .50:
            hit[j] = True
            iou[:, j] = 0
    return hit


def events(clean, old, hit, small, delta_u):
    rec = clean & ~old & hit
    lost = clean & old & ~hit
    return [rec.sum(), lost.sum(), rec.sum() - lost.sum(),
            (rec & small).sum() - (lost & small).sum(), delta_u]


def pooled(data, arm):
    return np.mean([sum(data[f"{c}_{m}"] for c in WEATHER) for m in names(arm)], axis=0)


def intervals(diff, draws):
    for j, metric in enumerate(EVENTS):
        values = diff[:, j][draws].sum(axis=1)
        yield (metric, diff[:, j].sum(), *np.percentile(values, [2.5, 97.5]))


def primary(root, repetitions):
    """Subtract within each matched draw before averaging the nine comparisons."""
    def read(c, seed, arm):
        a = np.load(root / f"boot_{c}_{seed}_{arm}.npy", allow_pickle=False)
        require(a.shape == (repetitions,) and np.isfinite(a).all(), (c, seed, arm))
        return a

    return np.mean([read(c, seed, "skip_fog") - read(c, seed, "uniform")
                    for c in WEATHER for seed in SEEDS], axis=0)


def manifest(root):
    with (root / "SHA256SUMS.txt").open() as stream:
        for line in stream:
            checksum, filename = line.rstrip().split(maxsplit=1)
            yield filename.lstrip("*"), checksum
