"""Offline tests. Fabricated samples and logits, no checkpoint imports."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emime_channels import DELAY, transmit
from emime_probes import sha, write_csv
from korean_run import MEDIAN, N, PILOT, THRESHOLDS, VIEWS, render
import korean_summary as ks


class Rendering(unittest.TestCase):
    def test_crop_and_channel_order(self):
        x = np.random.default_rng(0).uniform(-.3, .3, N+137).astype('<f4')
        y, audit = render(x)
        self.assertEqual(y.shape, (8, N))
        self.assertEqual(y.dtype, np.dtype('<f4'))
        self.assertEqual(audit['wrapped'], 0)
        np.testing.assert_array_equal(y[0], x[68:68+N])
        np.testing.assert_array_equal(y[1, DELAY:], y[0, :-DELAY])
        for i, c in enumerate(VIEWS[:6]):
            np.testing.assert_array_equal(y[i], transmit(y[0], c).wave)
        self.assertEqual(audit['inputs'], sha(y.tobytes()))
        self.assertEqual(audit['limited'], 0)
        self.assertAlmostEqual(10*np.log10(np.mean(y[6].astype(float)**2)), MEDIAN, places=5)
        np.testing.assert_array_equal(y[7], transmit(y[6], 'mulaw').wave)

    def test_wrap_and_peak_cap(self):
        x = np.array([.01, -.02, .03], dtype='<f4')
        y, audit = render(x)
        self.assertEqual(audit['wrapped'], 1)
        np.testing.assert_array_equal(y[0, -2:], x[:2])
        wave = np.zeros(N)
        wave[500] = -.1
        z, audit = render(wave)
        self.assertEqual(audit['limited'], 1)
        self.assertAlmostEqual(float(z[6, 500]), -1.)

    def test_bad_audio(self):
        for bad in ([], [0], [np.nan], [-1.001], [np.inf], [[.1], [.1]]):
            with self.assertRaises(ValueError):
                render(bad)

    def test_level_invariance_before_codec(self):
        x = np.linspace(-.1, .1, N, dtype='<f4')
        base, _ = render(x)
        y, _ = render(x*2)
        np.testing.assert_array_equal(base[6:], y[6:])
        self.assertFalse(np.array_equal(base[4], y[4]))


class Aggregation(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(ks.auc([1], [0, 1]), 75.)
        self.assertEqual(ks.auc([1, 2], [2, 3]), 12.5)
        for bad in ([], [float('nan')]):
            with self.assertRaises(ValueError):
                ks.auc(bad, [0])

    def test_threshold_equality_and_input_match(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ks, 'RUN', Path(tmp)):
            ident = dict(clip='x', system='CommonVoice')
            _, qa = render(np.full(N, .1))
            parts = [('example', [dict(id=ident)])]

            def save(model, **override):
                scores = {view: THRESHOLDS[model] for view in VIEWS}
                file = Path(tmp)/model/'example.csv'
                file.parent.mkdir(exist_ok=True)
                write_csv(file, [{**ident, **qa, **scores, **override}])
                meta = dict(sha256=sha(file.read_bytes()), commit=None, model=model,
                            threshold=THRESHOLDS[model], items=1,
                            pilot=PILOT['pilot_commit'], batch=1 if model == 'aasist' else 8)
                file.with_suffix('.json').write_text(json.dumps(meta))

            for model in THRESHOLDS:
                save(model)
            records, audits, meta = ks.load_parts(parts)
            self.assertEqual(len(records), 16)
            self.assertTrue(all(r['decision'] for r in records))
            self.assertEqual(len(audits), 1)
            for override in (dict(inputs='b'*64), dict(wide16=float('inf')), dict(clip='y')):
                save('mms', **override)
                with self.assertRaises(ValueError):
                    ks.load_parts(parts)

    def test_unmatched_totals_and_transitions(self):
        rows = []
        for model, cut in THRESHOLDS.items():
            for v in VIEWS:
                for i in range(200):
                    genuine = i < 100
                    ok = (v != 'mulaw' or i % 4 != 0)
                    pred = (genuine == ok)
                    system = 'CommonVoice' if genuine else ks.sfk.SYSTEMS[1+(i-100)//20]
                    rows.append(dict(system=system, clip=i, model=model, view=v,
                                     score=cut+1 if pred else cut-1, decision=pred))
        tables = ks.speechfake(rows)
        for r in tables['speechfake']:
            err = 25 if r['view'] == 'mulaw' else 0
            self.assertEqual((r['fpr'], r['miss'], r['auroc']), (err, err, 100-err))
        for r in tables['systems']:
            self.assertEqual(r['misses'], 5 if r['view'] == 'mulaw' else 0)
        for r in tables['speechfake_changes']:
            if r['view'] == 'mulaw':
                self.assertEqual((r['fpr_up'], r['miss_up'], r['miss_down']), (25, 25, 0))


if __name__ == '__main__':
    unittest.main()
