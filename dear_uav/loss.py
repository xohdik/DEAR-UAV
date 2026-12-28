"""Detector evidence and class, localization and background protection terms."""
import torch
from torch.nn import functional as F
from torchvision.ops import box_iou

from .protocol import TARGETS, WEIGHTS, factor
from .vision import SIDE, predict


def xyxy(rows, pad, scale):
    a = rows[:, 1:5]
    b = torch.cat((a[:, :2], a[:, :2] + a[:, 2:]), 1)
    return b * b.new_tensor([*scale, *scale]) + b.new_tensor([pad[0], pad[2]] * 2)


@torch.no_grad()
def best(t, c, boxes, scores):
    if not len(c):
        return c
    return torch.cat([(box_iou(u, boxes) * scores.T[v]).argmax(1)
                      for u, v in zip(t.split(32), c.split(32))])


def overlap(a, b, score=None):
    def area(q):
        return (q[:, 2:] - q[:, :2]).relu().prod(1)

    wh = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).relu()
    inter = wh.prod(1)
    numerator = inter if score is None else score * inter
    return numerator / (area(a) + area(b) - inter).clamp_min(1e-8)


@torch.no_grad()
def background(b, regions, pad):
    left, right, top, bottom = pad
    ok = (b[:, 0] >= left) & (b[:, 1] >= top)
    ok &= (b[:, 2] <= SIDE - right) & (b[:, 3] <= SIDE - bottom)
    ok &= (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    for block in regions.split(32):
        if len(block):
            ok &= ~(box_iou(block, b) > 0).any(0)
    return ok


def objective(net, det, ref, x, pad, scale, row, arm, weather):
    def annotation(name):
        return x.new_tensor(row[name]).reshape(-1, 9)

    g = annotation("targets")
    t = xyxy(g, pad, scale)
    c = g[:, 6].long() - 1
    wt = 1 + (g[:, 3] * g[:, 4] < 1024).float()
    with torch.no_grad():
        b, s = predict(det, x, pad)
        a, q = predict(det, ref, pad)
        j, h = best(t, c, b, s), best(t, c, a, q)
        sc, loc = s[j, c], overlap(t, b[j])
        if arm == "teacher":
            # Retain the teacher's multiplication order from the original run.
            qc = overlap(a[h], t, q[h, c])
            qd = overlap(b[j], t, sc)
        else:
            qc = q[h, c] * overlap(t, a[h])
            qd = sc * loc

    y = net(x)[0]
    by, sy = predict(det, y, pad)
    m = best(t, c, by, sy)
    qr = (overlap(by[m], t, sy[m, c]) if arm == "teacher"
          else sy[m, c] * overlap(t, by[m]))
    error = .1 * (F.l1_loss(y, ref) + F.l1_loss(net(ref)[0], ref))
    denom = wt.sum().clamp_min(1)
    if arm == "teacher":
        return ((wt / denom) * (qc > qd) * (qc - qr).relu()).sum() + error
    base = (wt * (qc > qd) * (qc - qr).relu()).sum() / denom + error
    strength = factor(arm, weather)
    if not strength:
        return base

    # Evaluate the same candidate indices as in the degraded view.
    active = (sc >= .25) & (loc >= .50)
    w = wt * active
    w = w / w.sum().clamp_min(1)
    cls = (w * (sc - sy[j, c] - .01).relu()).sum()
    location = (w * (loc - overlap(t, by[j]) - .01).relu()).sum()
    ignored = xyxy(annotation("ignore_metadata"), pad, scale)
    bg = background(b, torch.cat([t, ignored]), pad)
    cap = (s[bg].amax(1) + .01).clamp_max(.25)
    rise = (sy[bg].amax(1) - cap).relu()
    back = rise.topk(min(32, len(rise))).values.mean() if len(rise) else sy.sum() * 0
    return base + sum(strength * wgt * (term - target)
                      for wgt, term, target in zip(WEIGHTS, (cls, location, back), TARGETS))
