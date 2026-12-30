"""Signal invariants and end-to-end checks that do not require audio or weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from and_influence import read, ROOT, TARGET, write
from probe_10602 import features, interventions, mixtures, N, rms, SPLIT, SR
from summarize_10602 import blocks, index, join, summarize


class ProbeTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(3 * SR) / SR
        self.wave = .03*np.sin(2*np.pi*400*t) + .02*np.sin(2*np.pi*3000*t)
        self.wave[:SPLIT] *= .2
        self.sources = interventions(self.wave)
        self.y = mixtures(self.sources, 9)

    def test_support_and_rms(self):
        np.testing.assert_array_equal(self.sources["original"], self.wave[:N])
        self.assertTrue(np.all(self.sources["mute_end"][-1600:] == 0))
        self.assertTrue(np.all(self.sources["mute_start"][:SPLIT-160] == 0))
        self.assertEqual(self.sources["fade_end"][-1], 0)
        for x in self.sources.values():
            self.assertEqual(len(x), N)
            self.assertAlmostEqual(rms(x), rms(self.wave[:N]), places=12)
        with self.assertRaises(ValueError):
            interventions(self.wave[:N])

    def test_noise_and_gain(self):
        noise = self.y["original"] - self.wave[:N]
        for k, x in self.sources.items():
            np.testing.assert_allclose(self.y[k] - x, noise, atol=1e-8, rtol=0)
            self.assertAlmostEqual(20*np.log10(rms(x) / rms(self.y[k] - x)), 10, places=6)
        np.testing.assert_array_equal(2*self.y["original"], self.y["double"])
        self.assertFalse(np.array_equal(self.y["original"], mixtures(self.sources, 10)["original"]))

    def test_energy_and_bands(self):
        x = np.sin(2*np.pi*3000*np.arange(N)/SR)
        f = features(x)
        self.assertAlmostEqual(f["khz2_4_pct"], 100)
        self.assertAlmostEqual(f["first_900ms_pct"], 45)
        self.assertAlmostEqual(f["last_100ms_pct"], 5)
        self.assertEqual(features(x[:9000])["rest_dbfs"], "")
        self.assertLess(features(self.sources["stop_2_4k"])["khz2_4_pct"], .01)

    def test_validation(self):
        rows = [dict(condition=name, seed=s, input_sha256="ab"*32, score=1.)
                for name, seeds in blocks() for s in seeds]
        self.assertEqual(len(index(rows, ("score",))), 330)
        for broken in [rows[:-1], rows + rows[:1], [dict(rows[0], score=np.nan)] + rows[1:]]:
            with self.assertRaises(ValueError):
                index(broken, ("score",))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for model in ("mms", "aasist"):
                write(p / (model+".csv"), rows[:210])
                write(p / (model+"_followup.csv"), rows[210:][::-1])
            self.assertEqual(len(join(p)), 330)
            rows[0]["input_sha256"] = "cc"*32
            write(p / "mms.csv", rows[:210])
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                join(p)

    def test_replay(self):
        src = ROOT / "case10602"
        data = read(src / "probes.csv")
        genuine = read(src / "genuine.csv")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            summarize(data[::-1], genuine, p)
            records = {(r["condition"], r["first_seed"]): r for r in read(p / "responses.csv")}
            values = {(r["condition"], r["changed"]): int(r["delta_tp"])
                      for r in read(p / "replacement.csv")}
            acoustic = read(p / "acoustics.csv")
        self.assertEqual(len(records), 11)
        self.assertEqual(sum(int(r["n"]) for r in records.values()), 330)
        for r in records.values():
            self.assertEqual(int(r["loose_mms_fp"]), int(r["vetoes"])+int(r["and_fp"]))
        self.assertEqual(records["original", "0"]["vetoes"], "11")
        self.assertEqual(records["double", "0"]["vetoes"], "0")
        self.assertEqual(values["original", "both"], 30)
        self.assertEqual(values["double", "both"], 0)
        self.assertEqual(values["double", "aasist_only"], 0)
        self.assertEqual(values["double", "mms_only"], 29)
        self.assertEqual(sum(r["id"] == TARGET for r in genuine), 1)
        self.assertTrue(all(int(r["rank_low_first"]) == int(r["n_others"])+1
                            for r in acoustic if r["measure"] == "last_100ms_pct"))


if __name__ == "__main__":
    unittest.main()
