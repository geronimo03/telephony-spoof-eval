"""Offline synthetic checks. No speech, network access or checkpoints."""
import unittest

import numpy as np

import korean_metrics as km


def fixture():
    # Prompt p is read by TWO speakers. Its two synthetic files count once
    # each for misses and twice each for the within-prompt rank diagnostic.
    panel = [
        ("a", "A", "p", "genuine", 0, -2),
        ("b", "B", "p", "genuine", 2, -1),
        ("c", "B", "q", "genuine", -1, 0),
        ("d", "", "p", "V1", 0, -1),
        ("e", "", "p", "V2", 1, -2),
        ("f", "", "q", "V1", -2, 0),
        ("g", "", "q", "V2", -1, 1),
    ]
    rows = []
    for model in ("aasist", "mms"):
        for view in km.VIEWS:
            for clip, speaker, prompt, voice, base, other in panel:
                score = other if (model, view) == ("aasist", "mulaw") else base
                rows.append(dict(clip=clip, speaker=speaker, prompt=prompt, voice=voice,
                                 model=model, view=view, score=score, decision=score >= 0))
    return rows


class KoreanMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = km.analyze(fixture())

    def find(self, table, model="aasist", view="wide16", **kwargs):
        match = dict(model=model, view=view, **kwargs)
        row, = [r for r in self.tables[table] if all(r[k] == v for k, v in match.items())]
        return row

    def test_distinct_denominators_and_ties(self):
        r = self.find("overall")
        self.assertEqual((r["n_genuine"], r["false_alarms"]), (3, 1))
        self.assertEqual((r["n_spoof"], r["misses"]), (4, 2))
        self.assertEqual((r["n_pairs"], r["wins"], r["ties"]), (6, 3, 2))
        self.assertAlmostEqual(r["fpr"], 100/3)
        self.assertEqual(r["miss"], 50)
        self.assertAlmostEqual(r["rank"], 200/3)

    def test_per_speaker_and_voice(self):
        r = self.find("speakers", speaker="B")
        self.assertEqual((r["n_genuine"], r["fpr"], r["rank"]), (2, 50, 87.5))
        v = self.find("voices", voice="V1")
        self.assertEqual((v["n_spoof"], v["misses"], v["n_pairs"], v["wins"], v["ties"]),
                         (2, 1, 3, 2, 1))

    def test_gross_movement_and_net_change(self):
        r = self.find("contrasts", baseline="wide16", view="mulaw")
        self.assertEqual((r["fpr_up"], r["fpr_down"]), (2, 1))
        self.assertAlmostEqual(r["fpr_pp"], 100/3)
        self.assertEqual((r["miss_up"], r["miss_down"], r["miss_pp"]), (2, 2, 0))
        self.assertEqual((r["rank_up"], r["rank_down"], r["rank_pp"]), (1, 4, -25))
        self.assertEqual((r["rank_half_up"], r["rank_half_down"]), (1, 4))
        mms = self.find("contrasts", baseline="wide16", view="mulaw", model="mms")
        self.assertTrue(all(x == 0 for k, x in mms.items() if k not in ("model", "baseline", "view")))

    def test_separate_one_way_intervals(self):
        # Only two clusters per axis. Endpoints are the two cluster means.
        r = self.find("contrasts", baseline="wide16", view="mulaw")
        for metric, lo, hi in (("fpr_speaker", 0, 100), ("miss_prompt", -100, 100),
                               ("rank_speaker", -37.5, 0), ("rank_prompt", -50, -12.5)):
            self.assertEqual((r[metric + "_lo"], r[metric + "_hi"]), (lo, hi))

    def test_bootstrap_uses_micro_denominator(self):
        # A draw selecting one A and one B contains three real recordings.
        rows = [{}]
        km._intervals(rows, "fpr", [[1., 0., 0.]], np.array([0, 1, 1]), np.array([[1, 1]]))
        self.assertAlmostEqual(rows[0]["fpr_lo"], 100/3)
        self.assertAlmostEqual(rows[0]["fpr_hi"], 100/3)

    def test_input_order_and_reproducibility(self):
        self.assertEqual(self.tables, km.analyze(reversed(fixture())))

    def test_reject_ambiguous_or_missing_pairs(self):
        rows = fixture()
        repeated = [dict(r, clip="second") for r in rows if r["clip"] == "d"]
        for bad in ([], rows[1:], rows + rows[:1], rows + repeated,
                    [r for r in rows if r["clip"] != "d"]):
            with self.assertRaises(ValueError):
                km.analyze(bad)
        for key, value in (("prompt", "x"), ("score", np.nan), ("decision", "False"),
                           ("speaker", ""), ("view", "unknown")):
            with self.assertRaises(ValueError):
                km.analyze([dict(rows[0], **{key: value})] + rows[1:])


if __name__ == "__main__":
    unittest.main()
