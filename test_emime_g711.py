"""G.711 tests without model, media, network, audioop or FFmpeg dependencies."""
import hashlib
import unittest

import numpy as np

from emime_g711 import decode, encode


# Independent oracle captured from the pilot codec in CPython 3.12 audioop on
# little-endian Linux. For each law, hash lin2{u,a}law(pcm.tobytes(), 2) for
# pcm = -32768..32767 (int16 LE), then {u,a}law2lin(bytes(range(256)), 2).
# The decoder output also agrees with FFmpeg for all 256 codewords per law.
REFERENCE = {
    "mulaw": (
        "81d633c9e6972a18c74a58720b96cb8ca0bdd096d4060b646dd708c3b846019a",
        "3dab54339e520bb2c924826e3b72a917a2b612e9fd12fc867500f1d983a75827",
    ),
    "alaw": (
        "38488f6fd710f4686360edc4d38639f96c491595ef93f8eb8d62d5e07ca6ce7b",
        "e04788d110e58ff8c70c93b8480190d973e3b67876b6119abbaec766cc75c174",
    ),
}


class G711Tests(unittest.TestCase):
    def test_all_codes_and_pcm_inputs(self):
        pcm = np.arange(-32768, 32768, dtype=np.int16)
        codes = np.arange(256, dtype=np.uint8)
        for law, (enc_hash, dec_hash) in REFERENCE.items():
            with self.subTest(law=law):
                data = encode(pcm, law)
                samples = decode(codes, law)
                self.assertEqual(data.dtype, np.uint8)
                self.assertEqual(samples.dtype, np.int16)
                self.assertEqual(data.shape, pcm.shape)
                self.assertEqual(samples.shape, codes.shape)
                self.assertEqual(hashlib.sha256(data.tobytes()).hexdigest(), enc_hash)
                self.assertEqual(hashlib.sha256(samples.astype("<i2").tobytes()).hexdigest(), dec_hash)

    def test_signed_boundaries_and_zero(self):
        pcm = np.array([-32768, -1024, -1, 0, 1, 4, 1024, 32767], dtype=np.int16)
        mu = encode(pcm, "mulaw")
        a = encode(pcm, "alaw")
        np.testing.assert_array_equal(mu, [0x00, 0x4D, 0x7E, 0xFF, 0xFF, 0xFE, 0xCD, 0x80])
        np.testing.assert_array_equal(a, [0x2A, 0x7A, 0x55, 0xD5, 0xD5, 0xD5, 0xE5, 0xAA])
        np.testing.assert_array_equal(decode(mu, "mulaw"), [-32124, -1052, -8, 0, 0, 8, 1052, 32124])
        np.testing.assert_array_equal(decode(a, "alaw"), [-32256, -1008, -8, 8, 8, 8, 1056, 32256])
        np.testing.assert_array_equal(decode(np.array([0x7F, 0xFF], np.uint8), "mulaw"), [0, 0])

    def test_input_contract(self):
        for func, dtype in ((encode, np.int16), (decode, np.uint8)):
            with self.assertRaises(TypeError):
                func(np.zeros(5, np.float32), "mulaw")
            with self.assertRaises(ValueError):
                func(np.zeros((5, 2), dtype), "alaw")
            with self.assertRaises(ValueError):
                func(np.zeros(5, dtype), "unknown")


if __name__ == "__main__":
    unittest.main()
