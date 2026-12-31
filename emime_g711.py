"""G.711 codewords for mono 8 kHz PCM16, matching the pilot's audioop convention.

One octet per input sample. Callers handle resampling, headroom and float/PCM
conversion. There is no zero trap, DC removal, packet framing or dithering.
"""
from functools import lru_cache

import numpy as np


def _check(samples, dtype, law):
    if law not in ("mulaw", "alaw"):
        raise ValueError("Expected 'mulaw' or 'alaw'")
    if not isinstance(samples, np.ndarray) or samples.dtype != dtype:
        raise TypeError(f"Expected a {np.dtype(dtype)} array")
    if samples.ndim != 1:
        raise ValueError("Expected one mono vector")


@lru_cache(maxsize=2)
def _encoder(law):
    # Index by the 16 raw bits of a native-endian PCM sample. Widen before
    # magnitude conversion so that -32768 is safe. Right shifts are arithmetic.
    pcm = np.arange(65536, dtype=np.uint16).view(np.int16).astype(np.int32)
    if law == "mulaw":
        # Quantize to 14 bits *before* taking the magnitude. As in the pilot,
        # -1 becomes -1 after this shift, not zero. Bias = 132 in PCM16 units.
        mag = np.minimum(np.abs(pcm >> 2) + 33, 8191)
        segment = np.searchsorted(64 << np.arange(7), mag, side="right")
        mantissa = (mag >> (segment + 1)) & 15
        mask = np.where(pcm < 0, 0x7F, 0xFF)
    else:
        # A-law uses 13 bits and a one's-complement magnitude for negatives.
        reduced = pcm >> 3
        mag = np.where(pcm < 0, ~reduced, reduced)
        segment = np.searchsorted(32 << np.arange(7), mag, side="right")
        mantissa = (mag >> np.maximum(1, segment)) & 15
        mask = np.where(pcm < 0, 0x55, 0xD5)
    return (((segment << 4) | mantissa) ^ mask).astype(np.uint8)


@lru_cache(maxsize=2)
def _decoder(law):
    codes = np.arange(256, dtype=np.int32)
    fields = codes ^ (0xFF if law == "mulaw" else 0x55)
    segment = (fields >> 4) & 7
    mantissa = fields & 15
    if law == "mulaw":
        mag = ((132 + (mantissa << 3)) << segment) - 132
        signed = np.where(fields & 128, -mag, mag)
    else:
        base = 8 + (mantissa << 4) + np.where(segment == 0, 0, 256)
        mag = base << np.maximum(segment - 1, 0)
        signed = np.where(fields & 128, mag, -mag)
    return signed.astype(np.int16)


def encode(pcm, law):
    """Return uint8 G.711 codewords from a native-endian int16 vector."""
    _check(pcm, np.int16, law)
    return _encoder(law)[pcm.view(np.uint16)]


def decode(codes, law):
    """Return native-endian int16 PCM from a uint8 vector of G.711 codes."""
    _check(codes, np.uint8, law)
    return _decoder(law)[codes]
