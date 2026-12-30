"""Offline checks for the acoustic interventions and their pairing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from case_probes import (LENGTH, SR, TARGET, context_batches, controls, power,
                         probes, profile)
from case_summary import load_scores


class ProbeTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(47376)/SR
        self.wave = .04*np.sin(2*np.pi*140*t) + .02*np.sin(2*np.pi*450*t)
        self.x = self.wave[:LENGTH]
        self.y = dict(probes(TARGET, self.wave, 7))

    def test_control_power_and_gain(self):
        for name in ["white10", "white15", "white20", "low10", "high10", "rest10",
                     "band_0", "band_1000", "band_2000", "band_4000", "band_6000",
                     "omit_0", "omit_1000", "omit_2000", "omit_4000", "omit_6000"]:
            db = 10*np.log10(power(self.x)/power(self.y[name] - self.x))
            self.assertAlmostEqual(db, int(name[-2:]) if name.startswith("white") else 10)
        np.testing.assert_array_equal(self.y["double10"], 2*self.y["white10"])
        np.testing.assert_array_equal(dict(controls(self.wave, True))["clean"], self.x)

    def test_complementary_masks(self):
        for left, right in [("low_native", "high_native"), ("opening_only", "rest_only")]:
            np.testing.assert_allclose(self.y[left]+self.y[right]-self.x, self.y["white10"],
                                       rtol=0, atol=1e-12)
        f = np.fft.rfftfreq(LENGTH, 1/SR)
        for band, outside in [("low10", f >= 4000), ("high10", f < 4000),
                              ("band_1000", (f < 1000) | (f >= 2000))]:
            z = np.fft.rfft(self.y[band] - self.x)
            self.assertLess(np.abs(z[outside]).max(), 1e-10)

    def test_fixed_prefix_and_tail(self):
        x = {name: y for _, names, _, array in context_batches(self.wave, 60, 61)
             for name, y in zip(names, array)}
        for name in ("to2600_fixed", "full_fixed", "noise_tail"):
            np.testing.assert_array_equal(x[name][:LENGTH], x["prefix10"])
        np.testing.assert_array_equal(x["last2_fixed"], x["full_fixed"][-LENGTH:])
        i = LENGTH + 160
        np.testing.assert_allclose(x["full_fixed"][i:]-x["noise_tail"][i:],
                                   self.wave[i:], rtol=0, atol=1e-8)

    def test_spectral_power_and_score_join(self):
        f, p, _ = profile(self.x)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertAlmostEqual(p[f < 200].sum(), .8, places=3)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"aasist-0-1.csv"
            head = "id,condition,seed,score\n"
            row = "a,clean,-1,1.5\n"
            for data in (row+row, row.replace("1.5", "nan")):
                file.write_text(head+data)
                with self.assertRaises(ValueError):
                    load_scores(Path(tmp), "aasist")


if __name__ == "__main__":
    unittest.main()
