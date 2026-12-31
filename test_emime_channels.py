"""Signal-path invariants on synthetic signals. No source speech or weights."""
import io
import unittest

import numpy as np
import soundfile as sf

from emime_channels import (CELLS, CHANNELS, DELAY, M, N, SEEDS, views_for_arm, pcm16, render,
                            source_views, transmit)
from emime_probes import decode, mixtures, probes, rms, sha


def fixture():
    t = np.arange(M) / 16000
    return .06*np.cos(2*np.pi*150*t) + .02*np.sin(2*np.pi*4600*t)


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = fixture()
        cls.original = {k: y for k, y, _ in probes(cls.x, "target")}
        cls.info, cls.examples = {}, {}
        for key, wave, meta in render(cls.x, "target"):
            if key in cls.info:
                raise AssertionError("Duplicate view")
            cls.info[key] = meta
            if key[0] in (-1, 0):
                cls.examples[key] = wave

    def test_source_decode_both_rates(self):
        for rate, system in ((96000, "genuine"), (24000, "F5-TTS")):
            buf = io.BytesIO()
            t = np.arange(3*rate)/rate
            sf.write(buf, .05*np.sin(2*np.pi*500*t), rate, format="WAV")
            y = decode(buf.getvalue(), system)
            self.assertEqual(y.shape, (M,))
            self.assertEqual(y.dtype, np.float64)
            np.testing.assert_allclose(y[100:-100], .05*np.sin(
                2*np.pi*500*np.arange(100, M-100)/16000), atol=.0002)
            with self.assertRaises(ValueError):
                decode(buf.getvalue(), "genuine" if rate == 24000 else "F5-TTS")

    def test_grid_and_hash(self):
        expected = {(s, a, c, l, e) for a, c in CELLS for l, e in views_for_arm(a)
                    for s in (SEEDS[:1] if a == "clean" else SEEDS[1:])}
        self.assertEqual(len(expected), 781)
        self.assertEqual(self.info.keys(), expected)
        for (seed, arm, chan, level, end), r in self.info.items():
            self.assertEqual(r["samples"], N if end == "prefix" else M)
            self.assertEqual(len(r["code_sha256"]), 64 if chan in ("mulaw", "alaw") else 0)
            self.assertEqual(r["pcm_saturated"], 0)
            if arm == "clean":
                self.assertEqual((r["prefix_snr_db"], r["full_snr_db"]), ("", ""))
            elif arm == "rx10" or chan == "wide16":
                self.assertAlmostEqual(r["prefix_snr_db"], 10., places=5)
            if end.startswith("snr_"):
                self.assertAlmostEqual(r["prefix_snr_db"], r["full_snr_db"], places=5)
            elif chan == "wide16":
                orig = self.original[seed, "double" if level == "post_double" else level, end]
                self.assertEqual(r["input_sha256"], sha(orig.tobytes()))
        digest = sha(b"".join(bytes.fromhex(sha(w.tobytes())) for w in self.original.values()))
        source_views(self.x, "target", digest)
        with self.assertRaises(ValueError):
            source_views(self.x, "other-target", digest)

    def test_pairing_is_by_target_not_clip(self):
        n0 = dict(mixtures(self.x, "target"))
        x2 = .5*np.roll(self.x, 61)
        n1 = dict(mixtures(x2, "target"))
        n2 = dict(mixtures(self.x, "other-target"))
        for s in SEEDS[1:]:
            np.testing.assert_allclose(n0[s]/rms(self.x[:N]), n1[s]/rms(x2[:N]), atol=1e-15)
            self.assertFalse(np.array_equal(n0[s], n2[s]))

    def test_exact_prefix_and_shared_residual_gain(self):
        for (s, a, c, l, e), x in self.examples.items():
            self.assertEqual(x.dtype, np.dtype("<f4"))
            if e != "prefix":
                k = s, a, c, l, "prefix"
                np.testing.assert_array_equal(x[:N], self.examples[k])
                self.assertEqual(self.info[s, a, c, l, e]["residual_scale"],
                                 self.info[k]["residual_scale"])
            if l == "post_double":
                np.testing.assert_array_equal(x, 2*self.examples[s, a, c, "quiet", e])
        # Do not conflate doubling before a quantizer with doubling after it.
        for channel in CHANNELS:
            def get(level):
                return self.examples[0, "tx10", channel, level, "prefix"]
            self.assertEqual(np.array_equal(get("double"), get("post_double")),
                             channel in ("wide16", "delay16", "band8"))

    def test_receiver_control_preserves_residual_shape(self):
        for channel in CHANNELS[1:]:
            for end in ("prefix", "continued", "faded"):
                key = (channel, "quiet", end)
                clean = self.examples[(-1, "clean", *key)].astype(float)
                noisy = self.examples[(0, "tx10", *key)].astype(float)
                matched = self.examples[(0, "rx10", *key)].astype(float)
                scale = self.info[(0, "rx10", *key)]["residual_scale"]
                np.testing.assert_allclose(matched, clean + scale*(noisy-clean), atol=1e-8)
                ratio = 20*np.log10(rms(clean[:N])/rms((matched-clean)[:N]))
                self.assertAlmostEqual(ratio, 10., places=5)
                if end == "faded":
                    self.assertLess(self.info[(0, "rx10", *key)]["full_snr_db"], 9.)
        self.assertGreater(self.info[0, "tx10", "band8", "quiet", "prefix"]["prefix_snr_db"], 12.)

    def test_balancing_only_changes_tail_residual(self):
        for chan in CHANNELS:
            for arm in (("tx10",) if chan == "wide16" else ("tx10", "rx10")):
                for end in ("continued", "faded"):
                    k = 0, arm, chan, "quiet", "snr_" + end
                    y = self.examples[k].astype(float)
                    base = self.examples[-1, "clean", chan, "quiet", end].astype(float)
                    tx = self.examples[0, "tx10", chan, "quiet", end].astype(float)
                    np.testing.assert_array_equal(y[:N], self.examples[0, arm, chan, "quiet", end][:N])
                    beta = self.info[k]["tail_scale"]
                    np.testing.assert_allclose(y[N:]-base[N:], beta*(tx[N:]-base[N:]), atol=1e-8)
                    db = 20*np.log10(rms(base)/rms(y-base))
                    self.assertAlmostEqual(db, self.info[k]["prefix_snr_db"], places=5)

    def test_no_lookahead_and_latency(self):
        # Even a discontinuous tail must be unable to affect the prefix.
        x = np.zeros(M)
        x[N:] = .7
        imp = np.zeros(N)
        imp[500] = .5
        for channel in CHANNELS:
            y = transmit(x, channel).wave
            np.testing.assert_array_equal(y[:N], transmit(x[:N], channel).wave)
            pos = np.argmax(np.abs(transmit(imp, channel).wave))
            self.assertEqual(pos, 500 if channel == "wide16" else 500 + DELAY)
        self.assertEqual(DELAY, 40)

    def test_lowpass_rejects_alias(self):
        t = np.arange(N)/16000
        for freq, bound in ((1000, .01), (6000, .002)):
            x = .4*np.sin(2*np.pi*freq*t)
            y = transmit(x, "band8").wave.astype(float)[200:-200]
            ratio = rms(y)/rms(x)
            self.assertLess(abs(ratio - (1 if freq == 1000 else 0)), bound)

    def test_pcm_rounding_and_no_hidden_peak_normalization(self):
        pcm, count = pcm16(np.array([-1.1, -1., 0., .5, 1.0, 1.1]))
        np.testing.assert_array_equal(pcm, [-32768, -32768, 0, 16384, 32767, 32767])
        self.assertEqual(count, 3)
        x = np.ones(N)
        for channel in ("pcm8", "mulaw", "alaw"):
            self.assertGreater(transmit(x, channel).pcm_saturated, 0)
        self.assertGreater(transmit(x, "band8").wave.max(), 1.)

    def test_bad_input(self):
        for x in (np.zeros((N, 2)), np.zeros(N-1), np.zeros(N, int), np.full(N, np.nan),
                  np.full(N, 1.01), np.full(N, np.inf)):
            with self.assertRaises(ValueError):
                transmit(x, "alaw")
        with self.assertRaises(ValueError):
            transmit(np.zeros(N), "unsupported")
        with self.assertRaises(ValueError):
            source_views(np.zeros(M), "target")


if __name__ == "__main__":
    unittest.main()
