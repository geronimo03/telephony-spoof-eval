"""Causal telephone-channel probes on the locked EMIME float32 inputs.

No model or I/O here. The order is gain/noise -> channel -> optional control.
A 16 kHz sample clock is used at the model boundary for every channel.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import firwin, upfirdn

import emime_g711 as g711
from emime_probes import M, N, SEEDS, VIEWS as ORIGINAL_VIEWS, probes, rms, sha

CHANNELS = ("wide16", "delay16", "band8", "pcm8", "mulaw", "alaw")
CELLS = tuple((a, c) for a in ("clean", "tx10", "rx10") for c in CHANNELS
              if (a, c) != ("rx10", "wide16"))
VIEWS = (*ORIGINAL_VIEWS, ("post_double", "prefix"))
SNR_VIEWS = (("quiet", "snr_continued"), ("quiet", "snr_faded"))


def views_for_arm(arm):
    return VIEWS if arm == "clean" else VIEWS + SNR_VIEWS


# The same half-band low pass on both legs. Do NOT remove group delay or
# flush the filter. A fixed-prefix experiment must not see the next sample.
FIR = firwin(41, .5, window=("kaiser", 5.0))
DELAY = len(FIR) - 1  # 20 + 20 at 16 kHz


@dataclass(frozen=True)
class Signal:
    wave: np.ndarray
    pcm_saturated: int = 0
    code_sha256: str = ""  # physical G.711 stream, before diagnostic operations


def pcm16(x):
    """Same rounding and saturation as the pilot. Count out-of-range codes."""
    q = np.rint(np.asarray(x, dtype=np.float64) * 32768.)
    count = int(np.count_nonzero((q < -32768) | (q > 32767)))
    return np.clip(q, -32768, 32767).astype(np.int16), count


def transmit(x, channel):
    """Zero initial state per view, causal filtering, output length exactly len(x)."""
    x = np.asarray(x)
    if (x.ndim != 1 or x.dtype.kind != "f" or x.size not in (N, M)
            or not np.isfinite(x).all() or np.max(np.abs(x)) > 1):
        raise ValueError("Expected one finite, in-range EMIME waveform")
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel}")
    if channel == "wide16":
        return Signal(x.astype("<f4", copy=True))
    if channel == "delay16":
        return Signal(np.pad(x[:-DELAY], (DELAY, 0)).astype("<f4"))

    at8 = upfirdn(FIR, x.astype(np.float64), down=2)[:len(x)//2]
    saturated, code_hash = 0, ""
    if channel != "band8":
        pcm, saturated = pcm16(at8)
        if channel != "pcm8":
            codes = g711.encode(pcm, channel)
            code_hash = sha(codes.tobytes())
            pcm = g711.decode(codes, channel)
        at8 = pcm.astype(np.float64) / 32768.
    y = upfirdn(2 * FIR, at8, up=2)[:len(x)]
    return Signal(y.astype("<f4"), saturated, code_hash)


def source_views(x, pair, expected_digest=None):
    """The 60 original views in generator order, including the original headroom."""
    if np.shape(x) != (M,) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 2.961 s mono source")
    source = {k: wave for k, wave, _ in probes(x, pair)}
    if list(source) != [(s, l, e) for s in SEEDS for l, e in ORIGINAL_VIEWS]:
        raise ValueError("Original probe definition or order changed")
    if expected_digest is not None:
        hashes = [bytes.fromhex(sha(y.tobytes())) for y in source.values()]
        if sha(b"".join(hashes)) != expected_digest:
            raise ValueError("16 kHz inputs disagree with emime/inputs.csv")
    return source


def snr_db(signal, residual):
    """Reference-to-residual energy ratio in dB. Call with float64 arrays."""
    s, r = rms(signal), rms(residual)
    if not (np.isfinite(s) and s > 0 and np.isfinite(r) and r > 0):
        raise ValueError("Undefined signal/residual ratio")
    return float(20 * np.log10(s / r))


def make_block(source, channel, seed, clean):
    """One draw of one channel. rx10 shares one prefix scale across all endings.

    clean is the channel's no-added-noise rendering. A residual contains both
    the transmitted noise and its interaction with the nonlinear quantizer.
    """
    tx = clean if seed == -1 else {
        (l, e): transmit(source[seed, l, e], channel) for l, e in ORIGINAL_VIEWS
    }
    block = {}
    arms = ("clean",) if seed == -1 else ("tx10", "rx10")
    if channel == "wide16" and seed != -1:
        arms = ("tx10",)  # already at 10 dB, no duplicated observations
    for (level, end), signal in tx.items():
        base = clean[level, end].wave.astype(np.float64)
        raw = signal.wave.astype(np.float64)
        residual = raw - base
        for arm in arms:
            scale = 1.
            wave = signal.wave
            if arm == "rx10":
                db = snr_db(base[:N], residual[:N])
                scale = float(10 ** ((db - 10.) / 20))
                wave = (base + scale * residual).astype("<f4")
            block[arm, level, end] = (wave, signal, scale, scale)
            if (level, end) == ("quiet", "prefix"):
                block[arm, "post_double", end] = (2 * wave, signal, scale, scale)
            if seed != -1 and level == "quiet" and end != "prefix":
                # Diagnostic only. Match tail residual SNR to the ACTUAL prefix
                # ratio. Leave every prefix sample unmodified, including rounding.
                denom = rms(residual[N:])
                if not denom > 0:
                    raise ValueError("Cannot scale an empty tail residual")
                ratio = rms(wave[:N].astype(float)-base[:N]) / rms(base[:N])
                beta = float(ratio * rms(base[N:]) / denom)
                matched = wave.copy()
                matched[N:] = base[N:] + beta * residual[N:]
                block[arm, level, "snr_" + end] = (matched, signal, scale, beta)
    for (arm, level, end), (wave, _, scale, _) in block.items():
        if (wave.shape != (N if end == "prefix" else M,) or
                wave.dtype != np.dtype("<f4") or not np.isfinite(wave).all()):
            raise ValueError("Invalid model waveform")
        if end != "prefix":
            short, _, factor, _ = block[arm, level, "prefix"]
            if not np.array_equal(wave[:N], short) or scale != factor:
                raise ValueError(f"Endpoint changed prefix: {channel} {arm} {seed} {level}")
    return block


def render(x, pair, expected_digest=None):
    """Yield (seed, arm, channel, level, end), float32 wave, and audit fields.

    Retain one channel and one noise draw at a time. Full-window SNR is
    measured separately. Only snr_* diagnostic endings also match that ratio.
    """
    source = source_views(x, pair, expected_digest)
    for channel in CHANNELS:
        clean = {(l, e): transmit(source[-1, l, e], channel) for l, e in ORIGINAL_VIEWS}
        for seed in SEEDS:
            block = make_block(source, channel, seed, clean)
            for (arm, level, end), (wave, signal, scale, beta) in block.items():
                post = level == "post_double"
                baseline = clean["quiet" if post else level, end.removeprefix("snr_")]
                ref = baseline.wave.astype(np.float64) * (2 if post else 1)
                prefix_db = full_db = ""
                if seed != -1:
                    residual = wave.astype(np.float64) - ref
                    prefix_db = snr_db(ref[:N], residual[:N])
                    full_db = snr_db(ref, residual)
                    if (arm == "rx10" or channel == "wide16") and abs(prefix_db - 10) > 1e-5:
                        raise ValueError("Prefix SNR control failed")
                    if end.startswith("snr_") and abs(full_db-prefix_db) > 1e-5:
                        raise ValueError("Full-window SNR control failed")
                yield (seed, arm, channel, level, end), wave, dict(
                    input_sha256=sha(wave.tobytes()), samples=len(wave),
                    peak=float(np.max(np.abs(wave))),
                    over_fs=int(np.count_nonzero(np.abs(wave) > 1)),
                    pcm_saturated=signal.pcm_saturated,
                    clean_pcm_saturated=baseline.pcm_saturated,
                    code_sha256=signal.code_sha256,
                    clean_prefix_dbfs=float(20 * np.log10(rms(ref[:N]))),
                    residual_scale=scale, tail_scale=beta if end != "prefix" else "",
                    prefix_snr_db=prefix_db, full_snr_db=full_db)
