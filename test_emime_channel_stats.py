"""Offline tests with fabricated and published scores. Never load a model or fetch speech."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import emime_channel_stats as stats
from emime_probes import MODELS, OUT, SYSTEMS, read_csv
from emime_summary import load, manifest
from repeat_noise import THRESHOLDS


def fixture():
    # Three complete targets across two speakers. Speaker B has twice as many
    # trials as A. Varying scores make mispaired target/seed matches visible.
    speakers, scores = {"B": [], "A": []}, {}
    for pair, name in enumerate(("A", "B", "B")):
        for i, system in enumerate(SYSTEMS):
            clip = f"{pair}-{i}"
            speakers[name].append(dict(speaker=name, pair=pair, clip=clip, system=system))
            for arm, channel in stats.CELLS:
                seeds = stats.SEEDS[:1] if arm == "clean" else stats.SEEDS[1:]
                for seed in seeds:
                    for level, end in stats.views_for_arm(arm):
                        z = {m: t + 3*pair + max(seed, 0)/8 for m, t in THRESHOLDS.items()}
                        # One paired gain response in A. Both classes cross the
                        # threshold, yet the genuine now outranks each clone.
                        if (pair, arm, channel, level) == (0, "tx10", "mulaw", "double"):
                            z["aasist"] -= 1 if i == 0 else 2
                        scores[clip, seed, arm, channel, level, end] = z
    return speakers, scores


class ChannelStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp, patch.object(stats, "DRAWS", 200):
            stats.summarize(*fixture(), Path(tmp))
            cls.tables = {p.stem: read_csv(p) for p in Path(tmp).glob("*.csv")}

    def find(self, table, **filters):
        match = dict(model="aasist", group="clones", arm="tx10",
                     channel="mulaw", contrast="double")
        match.update(filters)
        rows = [row for row in self.tables[table] if all(row[k] == v for k, v in match.items())]
        self.assertEqual(len(rows), 1, match)
        return rows[0]

    def test_primary_readout(self):
        self.assertEqual(len(self.tables["primary"]), 36)
        row, = [r for r in self.tables["primary"] if (r["model"], r["channel"], r["contrast"])
                == ("aasist", "mulaw", "double")]
        self.assertEqual([float(row[k+"_delta_pp"]) for k in ("miss", "false_alarm", "matched_rank")],
                         [-50., 50., 25.])

    def test_macro_errors_and_raw_flips(self):
        fake = self.find("comparisons")
        real = self.find("comparisons", group="genuine")
        self.assertEqual((fake["trials"], fake["corrected"], fake["newly_wrong"]), ("60", "20", "0"))
        self.assertEqual((real["trials"], real["corrected"], real["newly_wrong"]), ("15", "0", "5"))
        self.assertEqual(float(fake["delta_pp"]), -50.)
        self.assertEqual(float(real["delta_pp"]), 50.)
        self.assertEqual(float(fake["score_delta"]), -1.)
        self.assertEqual(self.find("comparisons", group=SYSTEMS[1])["corrected"], "5")
        self.assertEqual(self.find("comparisons", arm="clean")["trials"], "12")
        self.assertEqual(float(self.find("by_speaker", speaker="A")["delta_pp"]), -100.)

    def test_matched_ranking_and_model_difference(self):
        rank = self.find("matched_ranking")
        self.assertEqual(float(rank["start_pct"]), 50.)
        self.assertEqual(float(rank["delta_pp"]), 25.)
        diff = self.find("model_differences", model=stats.MODEL_DIFF, metric="matched_rank")
        self.assertEqual(float(diff["delta_pp"]), 25.)

    def test_interaction_signs_and_shared_reference(self):
        for ref in ("pcm8", "band8", "wide16"):
            row = self.find("interactions", ref_arm="tx10", ref_channel=ref, metric="miss")
            self.assertEqual(float(row["delta_pp"]), -50.)
        corrected = self.find("interactions", arm="rx10", ref_arm="tx10",
                              ref_channel="mulaw", metric="miss", model=stats.MODEL_DIFF)
        self.assertEqual(float(corrected["delta_pp"]), 50.)
        refs = list(stats.references("rx10", "band8"))
        self.assertIn(("tx10", "wide16"), refs)
        self.assertIn(("rx10", "delay16"), refs)
        self.assertEqual(float(self.find("comparisons", contrast="post_gain")["delta_pp"]), 0.)
        self.assertEqual(float(self.find("comparisons", contrast="gain_order")["delta_pp"]), -50.)

    def test_paired_bootstrap_cancels_shared_speaker_variation(self):
        draws = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        z = np.array([-60., 80.])
        changes = {("clean", "wide16"): dict(aasist=z, mms=z),
                   ("clean", "delay16"): dict(aasist=z+10, mms=z-1)}
        paired, _ = stats.interactions(changes, draws)
        for row in paired:
            expected = {"aasist": 10., "mms": -1., stats.MODEL_DIFF: 11.}[row["model"]]
            self.assertEqual((row["low_pp"], row["high_pp"]), (expected, expected))


class PublishedBaselineTests(unittest.TestCase):
    def test_reproduces_both_published_tables(self):
        """Exactly replay the original draws, thresholds, pairings and weighting."""
        speakers = manifest()
        scores = {}
        for name, rows in speakers.items():
            block = load(OUT / "scores" / f"{name}.csv", MODELS, rows)
            for (clip, seed, level, end), row in block.items():
                arm = "clean" if seed == -1 else "tx10"
                z = {m: float(row[m]) for m in MODELS}
                scores[clip, seed, arm, "wide16", level, end] = z
                if level == "double":
                    scores[clip, seed, arm, "wide16", "post_double", end] = z

        # The two diagnostic tails were not present in the historical run.
        from emime_channels import VIEWS
        cells = (("clean", "wide16"), ("tx10", "wide16"))
        with (TemporaryDirectory() as tmp, patch.object(stats, "CELLS", cells),
              patch.object(stats, "views_for_arm", return_value=VIEWS),
              patch.object(stats, "NOISY", {})):
            stats.summarize(speakers, scores, Path(tmp))
            for filename, expected in (("comparisons.csv", 264), ("matched_ranking.csv", 60)):
                actual = {(r["model"], r["arm"], r["group"], r["contrast"]): r
                          for r in read_csv(Path(tmp) / filename)}
                original = read_csv(OUT / filename)
                self.assertEqual(len(original), expected)
                for r in original:
                    arm = {"clean": "clean", "10dB": "tx10"}[r["noise"]]
                    key = (r["model"], arm, r["group"], r["contrast"])
                    for field, value in r.items():
                        if field in ("model", "noise", "group", "contrast", "start", "stop"):
                            continue
                        col = "delta_pp" if field == "change_pp" else field
                        self.assertAlmostEqual(float(actual[key][col]), float(value),
                                               delta=1.01e-6, msg=(filename, key, field))


if __name__ == "__main__":
    unittest.main()
