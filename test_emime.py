"""Offline checks for the frozen EMIME sample and paired interventions."""
from collections import Counter, defaultdict
import unittest

import numpy as np

from emime_probes import M, N, OUT, SYSTEMS, mixtures, probes, read_csv, rms


class EmimeProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = np.arange(M) / 16000
        cls.x = .05 * np.cos(2*np.pi*150*t) + .02 * np.sin(2*np.pi*410*t)
        cls.views = {key: y for key, y, _ in probes(cls.x, "pair-a")}

    def test_levels_and_snr(self):
        self.assertEqual(len(self.views), 60)
        for level, db in (("quiet", -34.363493), ("median", -27.619514)):
            clean = self.views[-1, level, "prefix"].astype(float)
            self.assertAlmostEqual(20*np.log10(rms(clean)), db, places=5)
            for seed in range(5):
                noise = self.views[seed, level, "prefix"] - clean
                self.assertAlmostEqual(20*np.log10(rms(clean)/rms(noise)), 10, places=5)
        for seed in range(-1, 5):
            quiet = self.views[seed, "quiet", "prefix"]
            np.testing.assert_array_equal(self.views[seed, "double", "prefix"], 2*quiet)
            np.testing.assert_allclose(self.views[seed, "median", "prefix"],
                                       quiet * 10**(6.743979/20), rtol=3e-7)

    def test_noise_paired_by_target(self):
        a = dict(mixtures(self.x, "pair-a"))
        b = dict(mixtures(2*self.x, "pair-a"))
        c = dict(mixtures(self.x, "pair-b"))
        np.testing.assert_array_equal(a[-1], np.zeros(M))
        self.assertEqual(len({n.tobytes() for n in a.values()}), 6)
        for seed in range(5):
            np.testing.assert_array_equal(2*a[seed], b[seed])
            self.assertFalse(np.array_equal(a[seed], c[seed]))

    def test_exact_prefix_and_fade(self):
        self.assertEqual((N, M), (32000, 47376))
        faded = self.x.copy()
        faded[N:N+160] *= (1 + np.cos(np.pi*np.arange(160)/160)) / 2
        faded[N+160:] = 0
        for seed, noise in mixtures(self.x, "pair-a"):
            for end, source in (("continued", self.x), ("faded", faded)):
                np.testing.assert_array_equal(self.views[seed, "reference", end],
                                               (source + noise).astype("<f4"))
                for level in ("quiet", "median", "reference"):
                    np.testing.assert_array_equal(self.views[seed, level, end][:N],
                                                   self.views[seed, level, "prefix"])

    def test_invalid_audio(self):
        for index, value in ((0, np.nan), (-1, np.inf), (-1, 8.0)):
            bad = self.x.copy()
            bad[index] = value
            with self.assertRaises(ValueError), np.errstate(invalid="ignore"):
                list(probes(bad, "pair-a"))
        with self.assertRaises(ValueError):
            list(probes(np.zeros(M), "pair-a"))

    def test_manifest(self):
        rows = read_csv(OUT / "manifest.csv")
        self.assertEqual(len(rows), 185)
        for key in ("clip", "file", "sha256"):
            self.assertEqual(len({r[key] for r in rows}), len(rows))
        groups = defaultdict(list)
        for r in rows:
            groups[r["pair"]].append(r)
        self.assertEqual(len(groups), 37)
        for group in groups.values():
            self.assertCountEqual([r["system"] for r in group], SYSTEMS)
            self.assertEqual(len({(r["speaker"], r["language"]) for r in group}), 1)
        targets = [g[0] for g in groups.values()]
        self.assertEqual(Counter(r["language"] for r in targets), {"en": 26, "zh": 11})
        counts = Counter(r["speaker"] for r in targets)
        self.assertEqual(Counter(counts.values()), {2: 2, 3: 11})


class PairedTests(unittest.TestCase):
    def test_class_direction_and_macro_weight(self):
        from emime_summary import compare
        from repeat_noise import THRESHOLDS
        ids = np.array(["a", "b", "b", "b"])
        draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        for model, threshold in THRESHOLDS.items():
            initial = threshold + np.array([0, -1, -1, -1])
            final = threshold + np.array([-1, 1, -1, 1])
            fake, *_ = compare(initial, final, ids, False, model, draws)
            real, *_ = compare(initial, final, ids, True, model, draws)
            self.assertEqual((fake["newly_wrong"], fake["corrected"]), (2, 1))
            self.assertEqual((real["newly_wrong"], real["corrected"]), (1, 2))
            self.assertEqual(fake["from_pct"], 50.)
            self.assertAlmostEqual(fake["delta_pp"], -100/6)
            self.assertAlmostEqual(real["delta_pp"], 100/6)
            self.assertAlmostEqual(real["flip_pct"], 500/6)
            self.assertEqual(fake["any_flip"], 2)
            self.assertEqual(fake["score_delta"], real["score_delta"])

    def test_canceling_flips(self):
        from emime_summary import compare
        stats, *_ = compare(np.array([5., -5.]), np.array([-5., 5.]),
                            np.array(["x", "x"]), False, "mms", np.array([[0]]))
        self.assertEqual(stats["delta_pp"], 0.)
        self.assertEqual(stats["flip_pct"], 100.)
        self.assertEqual(stats["score_delta"], 0.)
        self.assertEqual(stats["mean_abs_score_change"], 10.)


if __name__ == "__main__":
    unittest.main()
