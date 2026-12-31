"""Integration tests for audit, per-speaker files and score joins. No models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import emime_channel_run as run
from emime_channels import M, N, render, source_views
from emime_probes import sha
from test_emime_channels import fixture


class RunnerTests(unittest.TestCase):
    def test_frozen_grid(self):
        speakers, hashes = run.locked()
        self.assertEqual((len(speakers), len(hashes)), (13, 185))
        self.assertEqual(sum(len(run.grid(rows)) for rows in speakers.values()), 144485)
        self.assertEqual(run.THRESHOLDS, {"aasist": -1.754345178604126,
                                          "mms": 0.9366294275969267})

    def test_batch_lengths_and_deduplication(self):
        seen = []

        def inspect(x):
            self.assertIn(x.shape[1], (N, M))
            self.assertLessEqual(len(x), 8)
            seen.extend(sha(y.tobytes()) for y in x)
            return np.max(x, axis=1)  # diagnostic scalar, not a detector

        def inputs():
            for k, wave, meta in render(fixture(), "example"):
                yield dict(zip(run.KEY, ("clip", *k), strict=True)), wave, meta

        results = run.score_clip(inputs(), "mms", inspect, 8)
        self.assertEqual(len(results), 781)
        self.assertLess(len(seen), len(results))
        self.assertEqual(len(set(seen)), len(seen))
        self.assertEqual(set(seen), {r["input_sha256"] for r in results})
        run.keyed(results, [{"clip": "clip"}], "mms")

    def test_guard_bad_scores_and_hash_mismatch(self):
        key = ("clip", -1, "clean", "wide16", "quiet", "prefix")
        fields = dict(zip(run.KEY, key, strict=True))
        fields.update(model="mms", score=1., input_sha256="ab"*32)
        for bad in ([], [fields, fields], [dict(fields, score=np.inf)],
                    [dict(fields, model="aasist")], [dict(fields, seed=6)]):
            with patch.object(run, "grid", return_value={key}), self.assertRaises(ValueError):
                run.keyed(bad, [], "mms")
        model_parts = {m: {key: dict(fields, model=m)} for m in run.MODELS}
        self.assertEqual(run.combine({key: fields}, model_parts)[key], dict(mms=1., aasist=1.))
        model_parts["mms"][key]["input_sha256"] = "cd"*32
        with self.assertRaises(ValueError):
            run.combine({key: fields}, model_parts)
        with self.assertRaises(ValueError):
            run.combine({key: fields}, {})

    def test_nonfinite_or_multicolumn_rejected(self):
        for z in (np.array([np.nan]), np.zeros((1, 2))):
            with self.assertRaises(ValueError):
                run.score_clip([({}, np.zeros(N), {"input_sha256": "ab"*32})],
                               "mms", lambda _: z, 8)

    def test_cache_only_and_source_hash(self):
        row = dict(file="absent.wav", sha256="aa"*32, system="genuine", pair="p", clip="clip")
        with (TemporaryDirectory() as folder, patch.object(run, "CACHE", Path(folder)),
              patch.object(run, "fetch", side_effect=AssertionError("Network forbidden"))):
            with self.assertRaises(FileNotFoundError):
                list(run.views_for(row, "bb"*32, True))

    def test_audit_round_trip(self):
        x = fixture()
        row = dict(clip="c", system="genuine", file="test.wav", sha256="aa"*32, pair="p")
        h = sha(b"".join(bytes.fromhex(sha(w.tobytes())) for w in source_views(x, "p").values()))
        with (TemporaryDirectory() as folder, patch.object(run, "fetch", return_value=b"data"),
              patch.object(run, "decode", return_value=x)):
            path = Path(folder)/"audit.csv"
            records = [dict(**fields, **meta) for fields, _, meta in run.views_for(row, h, False)]
            run.save_part(path, records, run.metadata())
            data, info = run.read_part(path, [row])
            self.assertEqual(len(data), 781)
            self.assertEqual(info["thresholds"], run.THRESHOLDS)
            with path.open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                run.read_part(path, [row])


if __name__ == "__main__":
    unittest.main()
