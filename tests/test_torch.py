"""Optional CPU tests using the full training environment. No weights or network needed."""
import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Install the full PyTorch environment")
class ModelTests(unittest.TestCase):
    def test_identity(self):
        import torch
        from dear_uav.models import AOD, Restorer
        net = Restorer()
        x = torch.rand(1, 3, 31, 45)
        y, gate = net(x)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 13060)
        self.assertEqual(tuple(gate.shape), (1, 1, 31, 45))
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(AOD()(x).shape, x.shape)

    def test_gradient(self):
        import torch
        from dear_uav.models import Restorer
        from dear_uav.loss import objective

        class Frozen(torch.nn.Module):
            def forward(self, image):
                boxes = image.new_tensor([[400, 400, 10, 10], [407, 407, 1, 1]])
                scores = image[:, :, 392:408, 392:408].mean().expand(2, 10)
                return torch.cat([boxes, scores], 1).T[None]

        x = torch.full((1, 3, 16, 16), .4)
        net = Restorer()
        row = dict(targets=[[1, 3, 3, 10, 10, 1, 1, 0, 0]], ignore_metadata=[])
        for arm in ("teacher", "base", "fixed", "uniform", "skip_fog"):
            net.zero_grad()
            loss = objective(net, Frozen(), x + .3, x, (392,) * 4, (1, 1), row, arm, "rain")
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(net.delta.weight.grad.abs().sum().item(), 0)

    def test_perfect_ap(self):
        import torch
        from dear_uav.protocol import CONDITIONS
        from dear_uav.score import average_precision, collect
        from dear_uav.protocol import sha
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "predictions/scene.npz"
            path.parent.mkdir()
            gt = [[i + 1, i * 20, 0, 10, 10, 1, i + 1, 0, 0] for i in range(10)]
            p = np.array([[i * 20, 0, i * 20 + 10, 10, .9, i] for i in range(10)], np.float32)
            jobs = [(c, "input") for c in CONDITIONS]
            np.savez(path, **{f"{c}_input_{kind}": p for c in CONDITIONS for kind in ("ap", "event")})
            data = collect(root, {"val/scene.jpg": {"targets": gt}}, {path.name: sha(path)}, jobs)
            self.assertFalse(data["rain_input"].any())
            self.assertGreater(average_precision(jobs[0], [0]).mean(), 99.)
