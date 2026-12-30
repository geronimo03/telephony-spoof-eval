"""Controlled input changes for ItW-28266. Run each detector in a separate process."""
import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
import soundfile as sf

from repeat_noise import PILOT, MODELS, protocol, setup_model, test_rows

TARGET = "ItW-28266"
SR = 16000
LENGTH = 2 * SR
BINS = (0, 300, 1000, 2000, 4000, 6000, 8001)
FIELDS = ("id", "condition", "seed", "samples", "input_sha256", "score")


def sources(repo, archive):
    data = protocol(repo)
    args = SimpleNamespace(itw=archive, seed=PILOT["seed"], limit=PILOT["limit"])
    audio, speakers = {}, {}
    with data.dataset(args) as (rows, get):
        for row in test_rows(rows):
            if row["Label"] != "fake":
                continue
            x, sr = sf.read(get(row), dtype="float32")
            if sr != SR or x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError(row["ID"])
            # Match the reference peak handling before any intervention.
            x /= max(1., float(np.abs(x[:LENGTH]).max()))
            audio[row["ID"]] = x.astype(np.float64)
            speakers[row["ID"]] = row["Speaker"]
    if len(audio) != 27 or len(audio[TARGET]) != 47376:
        raise ValueError("Unexpected test inputs")
    return audio, speakers


def power(x):
    return np.mean(x * x)


def profile(x):
    f, p = welch(x, SR, window="hann", nperseg=1600, noverlap=1440,
                 nfft=3200, detrend=False)
    p /= p.sum()
    bands = [p[(f >= a) & (f < b)].sum() for a, b in zip(BINS, BINS[1:])]
    return f, p, 10 * np.log10(np.maximum(bands, 1e-15))


def neighbors(audio, speakers):
    """Three nearest same-speaker fakes by six log power fractions, without detector scores."""
    ref = profile(audio[TARGET][:LENGTH])[2]
    distances = {k: np.linalg.norm(profile(x[:LENGTH])[2] - ref)
                 for k, x in audio.items() if k != TARGET and speakers[k] == speakers[TARGET]}
    return sorted(distances, key=distances.get)[:3]


def highpass(x):
    return sosfiltfilt(butter(4, 200, fs=SR, btype="highpass", output="sos"), x)


def controls(wave, target):
    x = wave[:LENGTH]
    yield "clean", x
    if target:
        yield "double_clean", 2 * x
        yield "hp200_clean", highpass(x)
        yield "shift_clean", wave[5760:5760+LENGTH]
        yield "full_clean", wave


def noise_for(x, raw, db=10):
    return raw * np.sqrt(power(x) / power(raw)) * 10 ** (-db / 20)


def probes(uid, wave, seed):
    """Keep the source untouched except for explicitly named gain, HP and context tests."""
    x = wave[:LENGTH]
    rng = int(hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest()[:16], 16)
    raw = np.random.default_rng(rng).standard_normal(len(wave))
    r = raw[:len(x)]
    n = noise_for(x, r)
    yield "white10", x + n
    yield "white20", x + noise_for(x, r, 20)
    yield "double10", 2 * (x + n)

    # Split only the added noise. Orthogonal DFT bands retain the original phases.
    freq = np.fft.rfftfreq(len(x), 1 / SR)
    spectrum = np.fft.rfft(n)
    low = np.fft.irfft(spectrum * (freq < 4000), n=len(x))
    high = n - low
    yield "low10", x + noise_for(x, low)
    yield "high10", x + noise_for(x, high)
    if uid != TARGET:
        return

    yield "low_native", x + low
    yield "high_native", x + high
    for lo, hi in ((0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8001)):
        part = np.fft.irfft(spectrum * ((freq >= lo) & (freq < hi)), n=len(x))
        yield f"band_{lo}", x + noise_for(x, part)
        yield f"omit_{lo}", x + noise_for(x, n - part)

    # A 10 ms cosine crossfade centered 360 ms from the start.
    t = np.arange(len(x)) / SR
    head = (1 + np.cos(np.pi * np.clip((t - .355) / .010, 0, 1))) / 2
    yield "opening_only", x + n * head
    yield "rest_only", x + n * (1 - head)
    yield "rest10", x + noise_for(x, n * (1 - head))
    yield "white15", x + noise_for(x, r, 15)

    # A 2x2 control separates modifying speech from reducing the added noise power.
    hp = highpass(x)
    reduced = noise_for(hp, r)
    yield "hp200_same_noise", hp + n
    yield "hp200_10", hp + reduced
    yield "reduced_noise", x + reduced

    # Use the same draw at overlapping source times and set 10 dB per window.
    shifted = wave[5760:5760+LENGTH]
    yield "shift10", shifted + noise_for(shifted, raw[5760:5760+LENGTH])
    yield "full10", wave + noise_for(wave, raw)


def batches(audio, peers, start, stop):
    for uid in [TARGET, *peers]:
        wave = audio[uid]
        grouped = {}
        if start == 0:
            for name, y in controls(wave, uid == TARGET):
                grouped.setdefault(len(y), []).append((name, -1, y))
        for seed in range(start, stop):
            if uid != TARGET and seed >= 30:
                break
            for name, y in probes(uid, wave, seed):
                grouped.setdefault(len(y), []).append((name, seed, y))
        for entries in grouped.values():
            names, seeds, inputs = zip(*entries)
            x = np.asarray(inputs, dtype="<f4")
            if not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
                raise ValueError(f"Invalid probe for {uid}")
            yield uid, names, seeds, x


def run(args):
    if args.model == "aasist":
        import aasist_adapter  # Resolve this repository's models package first.
    audio, speakers = sources(args.pilot_repo, args.itw)
    score = setup_model(args)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.model}-{args.start:02d}-{args.stop:02d}.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for uid, names, seeds, x in batches(audio, neighbors(audio, speakers), args.start, args.stop):
            z = score(x)
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite scores")
            for name, seed, y, v in zip(names, seeds, x, z, strict=True):
                writer.writerow((uid, name, seed, len(y), hashlib.sha256(y.tobytes()).hexdigest(), float(v)))
            print(f"{args.model} {uid} {x.shape}", flush=True)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--checkpoint", type=Path, default=Path("telephony-assets/model.safetensors"))
    p.add_argument("--out", type=Path, default=Path("runs/case28266"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=60)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if not 0 <= args.start < args.stop <= 60 or args.threads < 1:
        p.error("Invalid seed range or thread count")
    args.batch_size = 1 if args.model == "aasist" else 8
    run(args)
