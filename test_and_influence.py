"""Offline checks for the ItW-10602 threshold and influence analysis."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from and_influence import ROOT, TARGET, analyze, fit, load, predictions, read


class InfluenceTests(unittest.TestCase):
    def test_strict_ties_and_disabled_gates(self):
        # The two tied genuine scores cannot be split to spend a one-FP cap.
        m = np.array([1, 1, 0, 1])
        y = np.array([False, False, True, True])
        self.assertEqual(fit(m, m, y, 1), (1, 1, np.inf))
        self.assertEqual(fit(m, m, y, 2), (np.inf, np.inf, np.inf))
        a = np.array([3, 3, 0, 2])
        cuts = fit(m, a, y, 0)
        self.assertEqual(cuts, (1, np.inf, 3))
        base, _, both = predictions(m, a, cuts)
        np.testing.assert_array_equal(base, [False, False, True, False])
        np.testing.assert_array_equal(both, y)

    def test_exhaustive_reference_with_ties(self):
        rng = np.random.default_rng(10602)
        y = np.arange(10) < 4
        for _ in range(10):
            m, a = rng.integers(-2, 3, size=(2, len(y)))
            thresholds = product(np.r_[np.unique(m), np.inf], np.r_[np.unique(a), np.inf])
            grid = [(m < tm) & (a < ta) for tm, ta in thresholds]
            for cap in range(7):
                base, _, both = predictions(m, a, fit(m, a, y, cap))
                self.assertLessEqual(both[~y].sum(), cap)
                self.assertLessEqual(base[~y].sum(), cap)
                self.assertEqual(both[y].sum(), max(p[y].sum() for p in grid if p[~y].sum() <= cap))
                self.assertGreaterEqual(both[y].sum(), base[y].sum())

    def test_invalid_fit_inputs(self):
        for m, a, y, cap in [
            ([1], [0, 1], [1, 0], 1), ([np.inf, 0], [0, 1], [0, 1], 1),
            ([1, 2], [0, np.nan], [0, 1], 1), ([1, 2], [0, 1], [0, 2], 0),
            ([1, 2], [0, 1], [1, 1], 0), ([1, 2], [0, 1], [0, 1], -1),
            ([1, 2], [0, 1], [0, 1], .5), ([1, 2], [0, 1], [0, 1], 2),
        ]:
            with self.assertRaises(ValueError):
                fit(m, a, y, cap)

    def test_trial_alignment(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("run.json", "controls.csv"):
                (out / name).write_bytes((ROOT / "noise30" / name).read_bytes())
            name = "scores_snr10.csv"
            lines = (ROOT / "noise30" / name).read_text().splitlines()
            for bad in [lines[:-1], lines + [lines[1]], lines[:-1] + [lines[1]],
                        lines[:-1] + ["ItW-10602,1234,1,2"]]:
                (out / name).write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    load(out)

    def test_published_scores(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            analyze(ROOT / "noise30", out)
            points = {(r["sample"], r["policy"]): r for r in read(out / "operating_points.csv")}
            deleted = read(out / "deletions.csv")
            recording = {r["id"]: r for r in read(out / "by_recording.csv")}
            sensitivity = read(out / "cap_sensitivity.csv")
        self.assertEqual(len(sensitivity), 32)
        for r in sensitivity + deleted:
            self.assertLessEqual(int(r["and_fp"]), int(r["cap"]))
            self.assertEqual(int(r["delta_tp"]), int(r["gained_tp"]) - int(r["lost_tp"]))
        self.assertEqual(len(deleted), 45)
        self.assertEqual([r["omitted_id"] for r in deleted if r["delta_tp"] == "0"], [TARGET])
        self.assertEqual(len(recording), 72)
        self.assertEqual(sum(int(r["vetoes"]) for r in recording.values() if r["label"] == "real"), 13)
        self.assertEqual(recording[TARGET]["vetoes"], "11")
        cols = "mms_tp mms_fp loose_tp loose_fp and_tp and_fp gained_tp lost_tp".split()
        for key, expected in [
            (("full", "clean_dev"), [689, 64, 689, 64, 352, 30, 0, 337]),
            (("full", "fit_proportional"), [692, 64, 737, 77, 722, 64, 43, 13]),
            (("without_target", "frozen_full_fit"), [692, 59, 737, 62, 722, 60, 43, 13]),
            (("without_target", "fit_proportional"), [737, 62, 737, 62, 737, 62, 0, 0]),
            (("without_target", "fit_same_count"), [737, 64, 737, 64, 737, 64, 0, 0]),
        ]:
            self.assertEqual([int(points[key][c]) for c in cols], expected)
        self.assertEqual(points["omit_target_vetoes", "fit_proportional"]["delta_tp"], "0")
        self.assertEqual(points["omit_target_other", "fit_proportional"]["delta_tp"], "29")


if __name__ == "__main__":
    unittest.main()
