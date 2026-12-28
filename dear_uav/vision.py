"""Restore at native aspect ratio before letterboxing for the frozen detector."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms

from .protocol import CLASSES, digest, require

SIDE = 800


def detector(path, device):
    from ultralytics import YOLO
    require(path.is_file(), path)
    model = YOLO(str(path.resolve())).model.float().to(device).eval().requires_grad_(False)
    require(tuple(model.names[i] for i in range(len(model.names))) == CLASSES, "Class order")
    return model


def inputs(path, checksum, device):
    raw = path.read_bytes()
    require(digest(raw) == checksum, path)
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None, path)
    x = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(device).float() / 255
    height, width = x.shape[-2:]
    h, w = (round(SIDE * n / max(height, width)) for n in (height, width))
    left, top = (SIDE - w) // 2, (SIDE - h) // 2
    x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
    return x, (left, SIDE - w - left, top, SIDE - h - top), (w / width, h / height)


def predict(det, x, pad):
    out = det(F.pad(x, pad, value=114 / 255))
    if isinstance(out, (tuple, list)):
        out = out[0]
    p = out[0].T
    require(p.shape[1] == 14, p.shape)
    center, radius = p[:, :2], p[:, 2:4] / 2
    return torch.cat([center - radius, center + radius], 1), p[:, 4:]


def boxes(b, s, y, pad, scale, threshold):
    i, c = torch.where(s >= threshold)
    b, v = b[i], s[i, c]
    j = batched_nms(b, v, c, .7)[:600]
    b = b[j]
    b[:, 0::2] = (b[:, 0::2] - pad[0]).clamp(0, y.shape[-1]) / scale[0]
    b[:, 1::2] = (b[:, 1::2] - pad[2]).clamp(0, y.shape[-2]) / scale[1]
    return torch.cat([b, v[j, None], c[j, None].float()], 1).cpu().numpy()
