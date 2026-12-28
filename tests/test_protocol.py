import csv
import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from dear_uav.audit import audit
from dear_uav.detector import label_text
from dear_uav.metrics import events, match
from dear_uav.prepare import index, parse_labels
from dear_uav.protocol import WEATHER, bind, factor, names, schedules, sha
from dear_uav.summary import main as summary
from dear_uav.weather import variants


class ProtocolTests(unittest.TestCase):
    def test_annotations(self):
        data = (b"0,1,5,5,1,10,0,1,\n" * 2 + b"0,1,3,2,0,0,0,1\n0,1,0,2,1,1,0,1\n")
        rows = parse_labels(data)
        self.assertEqual(rows["targets"], [[1, 0, 1, 5, 5, 1, 10, 0, 1]])
        self.assertEqual(rows["ignore_metadata"][0][0], 3)
        self.assertEqual(label_text(dict(rows, size=(10, 10))).split()[0], "9")
        with self.assertRaises(ValueError):
            parse_labels(b"0,0,1,1,1,15,0,1")

    def test_index_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "VisDrone2019-DET-train"
            for folder in ("images", "annotations"):
                (base / folder).mkdir(parents=True)
            Image.new("RGB", (12, 18)).save(base / "images/001_2.jpg")
            (base / "annotations/001_2.txt").write_text("1,2,3,4,1,1,0,0\n")
            rows = index(Path(tmp), "train")
            self.assertEqual(rows["train/001_2.jpg"]["prefix"], "001")
            path = base / "lock.json"
            self.assertEqual(bind(path, rows), bind(path, rows))
            with self.assertRaises(ValueError):
                bind(path, {})

    def test_weather(self):
        image = Image.new("RGB", (90, 60), (70, 80, 90))
        depth = np.arange(5400, dtype=np.float32).reshape(60, 90)

        def render(key):
            return {(c, level): pic.tobytes() for c, level, pic in variants(key, image, depth)}

        first = render("train/a.jpg")
        self.assertEqual(len(first), 9)
        self.assertEqual(first, render("train/a.jpg"))
        self.assertNotEqual(first["lowlight", 3], render("train/b.jpg")["lowlight", 3])
        with self.assertRaises(ValueError):
            list(variants("train/a.jpg", image, depth * 0))

    def test_matched_schedules(self):
        ids = list(range(960))
        for seed in (42, 123, 456):
            small = schedules(ids, 96, seed)
            large = schedules(ids, 960, seed)
            for a, b, n, repeats in zip(small, large, (25920, 2880), (3, 1)):
                self.assertEqual(len(a), n)
                self.assertEqual([r[1:] for r in a], [r[1:] for r in b])
                self.assertEqual(set(Counter(a).values()), {10 * repeats})
                self.assertEqual(set(Counter(b).values()), {repeats})
                self.assertEqual({r[0] for r in a}, set(ids[:96]))
            self.assertTrue(all(level == 3 for _, level, _ in large[1]))
        self.assertEqual([factor("skip_fog", c) for c in WEATHER], [1, 0, 1])
        self.assertEqual(sum(factor("uniform", c) for c in WEATHER), 2)

    def test_events(self):
        gt = np.array([[1, 0, 0, 10, 10, 1, 1, 0, 0], [2, 20, 0, 10, 10, 1, 2, 0, 0]])
        pred = np.array([[0, 0, 10, 10, .25, 0], [0, 0, 10, 10, .8, 0],
                         [20, 0, 30, 10, .9, 0], [20, 0, 30, 10, .249, 1]])
        old = match(gt, pred)
        np.testing.assert_array_equal(old, [True, False])
        self.assertEqual(events(old | ~old, old, ~old, ~old, -1), [1, 1, 0, 1, -1])
        self.assertFalse(match(gt, np.empty((0, 6))).any())

    def test_paired_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "draws.npy", np.array([[0, 0], [0, 1], [1, 1]]))
            data = {}
            with (root / "metrics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["view", "class", "model", "condition", "mAP"])
                for c in WEATHER:
                    for offset, arm in enumerate(("uniform", "skip_fog")):
                        for m in names(arm):
                            values = np.array([10., 20., 30.]) + offset
                            np.save(root / f"boot_{c}_{m}.npy", values)
                            writer.writerow(["main", "all", m, c, values.mean()])
                            data[f"{c}_{m}"] = np.zeros((2, 5))
            np.savez(root / "events.npz", **data)
            np.save(root / "primary_delta.npy", np.ones(3))
            lines = [f"{sha(p)}  {p.name}\n" for p in root.iterdir()]
            (root / "SHA256SUMS.txt").write_text("".join(lines))
            with redirect_stdout(io.StringIO()):
                point, samples = audit(root)
            self.assertEqual(point, 1.)
            np.testing.assert_array_equal(samples, np.ones(3))
            (root / "metrics.csv").write_text("changed")
            with self.assertRaises(ValueError):
                audit(root)

    def test_reference_tables(self):
        with redirect_stdout(io.StringIO()):
            summary()
