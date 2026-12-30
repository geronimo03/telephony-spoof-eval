"""Offline tests. The bundled checkpoint is sufficient, no corpus is needed."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aasist_adapter import AASISTScorer
from compare_mms import read_score
from evaluate_itw import check_protocol, score_split


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.scorer = AASISTScorer()

    def test_official_score_after_repeat_and_crop(self):
        # Independent of data_utils.pad, using a non-divisor of the target length.
        x = np.random.default_rng(14).normal(0, 0.1, (2, 12143)).astype("float32")
        repeated = np.tile(x, (1, 6))[:, :64600].copy()
        self.assertFalse(self.scorer.model.training)
        with torch.inference_mode():
            _, logits = self.scorer.model(torch.from_numpy(repeated))
        np.testing.assert_allclose(self.scorer.score(x), logits[:, 1].numpy(), atol=1e-6)

    def test_invalid_audio(self):
        for x in (np.zeros(20), np.empty((1, 0)), np.ones((1, 5), dtype=int),
                  np.array([[np.nan]]), np.array([[np.inf]])):
            with self.subTest(shape=x.shape), self.assertRaises(ValueError):
                self.scorer.score(x)


class ProtocolTest(unittest.TestCase):
    def test_reject_different_manifest(self):
        with self.assertRaises(ValueError):
            check_protocol([{"ID": "other"}])

    def test_comparison_matches_evaluator_score(self):
        row = {"ID": "example", "BonaFideLogit": "1.5", "Score": "[0, 1.5]"}
        self.assertEqual(read_score(row), 1.5)
        for invalid in ("nan", "-1.5", "inf"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                read_score(dict(row, BonaFideLogit=invalid))

    def test_views_labels_and_scalar_export(self):
        views = np.array([[-2., 0.], [1.25, 0.]], dtype="<f4")
        protocol = SimpleNamespace(CONDITIONS=("clean", "band8"),
                                   make_views=lambda *args: views)
        rows = [dict(ID="v", Proportion="valid", Label="real"),
                dict(ID="t", Proportion="test", Label="fake")]
        scorer = SimpleNamespace(score=lambda x: x[:, 0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for split in ("valid", "test"):
                digest = score_split(protocol, scorer, rows, lambda r: None, split, out)
                batch = views[:1] if split == "valid" else views
                self.assertEqual(digest, hashlib.sha256(batch.tobytes()).hexdigest())
            self.assertFalse((out / "valid_band8.csv").exists())
            for name, uid, label, expected in (("valid_clean", "v", "1", -2.),
                                                ("test_clean", "t", "0", -2.),
                                                ("test_band8", "t", "0", 1.25)):
                with (out / f"{name}.csv").open() as f:
                    row, = csv.DictReader(f)
                self.assertEqual((row["ID"], row["Label"]), (uid, label))
                self.assertEqual(float(row["BonaFideLogit"]), expected)
                a, b = json.loads(row["Score"])
                self.assertEqual(b - a, expected)


if __name__ == "__main__":
    unittest.main()
