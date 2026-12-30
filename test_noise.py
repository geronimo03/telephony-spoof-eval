"""Offline tests for split/seed separation and paired error counts."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from repeat_noise import CONDITIONS, MODELS, SEEDS, THRESHOLDS, make_batch
from summarize_noise import overlap, per_model


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class NoiseStudy(unittest.TestCase):
    def test_controls_never_enter_fresh_draws(self):
        def views(source, row, seed, seconds):
            self.assertEqual(seconds, 2.0)
            return np.array([[seed, index] for index in range(8)])

        x = make_batch(SimpleNamespace(make_views=views), lambda row: None, {})
        self.assertEqual(x.shape, (128, 2))
        self.assertTrue(np.all(x[:8, 0] == 1234))
        self.assertEqual(SEEDS, tuple(range(30)))
        np.testing.assert_array_equal(x[8:, 0], np.repeat(SEEDS, 4))
        np.testing.assert_array_equal(x[8:, 1], np.tile([4, 5, 6, 7], 30))

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.real = np.array([False, False, True, True])
        self.trials = [dict(ID=str(i), Label="real" if y else "fake")
                       for i, y in enumerate(self.real)]
        self.base = {}
        self.noise = {}
        for m in MODELS:
            good = THRESHOLDS[m] + np.array([-1, -1, 1, 1])
            self.base[m] = np.tile(good[:, None], (1, 8))
            self.noise[m] = np.tile(good[:, None, None], (1, 30, len(CONDITIONS)))

    def test_same_draw_overlap_and_equality_rule(self):
        self.noise["aasist"][0, :5, 0] = THRESHOLDS["aasist"]
        self.noise["mms"][0, 4:9, 0] = THRESHOLDS["mms"]
        self.base["aasist"][0, 0] = THRESHOLDS["aasist"]
        self.noise["mms"][2, 0, 0] = THRESHOLDS["mms"] - 1
        overlap(self.trials, self.real, self.base, self.noise, self.out)
        fake, clean, real = rows(self.out / "overlap.csv")[:3]
        self.assertEqual(fake["both_wrong"], "1")
        self.assertEqual(fake["mms_only_wrong"], "4")
        self.assertEqual(clean["n_trials"], "30")
        self.assertEqual(clean["both_wrong"], "0")
        self.assertEqual(real["mms_only_wrong"], "1")

    def test_bandwidth_reference_and_speaker_resampling_unit(self):
        self.base["aasist"][0, 1] = THRESHOLDS["aasist"]
        self.noise["aasist"][1, :15, 0] = THRESHOLDS["aasist"]
        def interval(speakers, delta, bootstrap, seed):
            self.assertEqual(len(delta), 2)  # Two clips, even with 30 draws.
            return 0, 0
        metrics = SimpleNamespace(_interval=interval, _curve=lambda real, z: (0, 1, 0))
        per_model(self.real, np.arange(4), self.base, self.noise, metrics, self.out)
        paired = rows(self.out / "paired.csv")
        row = paired[1]
        self.assertEqual(row["reference"], "band8")
        self.assertEqual(row["new_errors"], "15")
        self.assertEqual(row["corrected_errors"], "30")
        self.assertAlmostEqual(float(row["mean_rate_change"]), -0.25)
        self.assertEqual(len(rows(self.out / "by_seed.csv")), 240)


if __name__ == "__main__":
    unittest.main()
