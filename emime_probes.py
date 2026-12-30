"""Paired gain and endpoint replication on RVCBench cross-lingual EMIME targets."""
import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from repeat_noise import ROOT, MODELS, protocol, setup_model

REV = "365897b08925e241672731f25bcb5edc5857417f"
BASE = f"https://huggingface.co/datasets/Nanboy/RVCBench-Cloned-Speech/resolve/{REV}/data/"
OUT = ROOT / "emime"
CACHE = ROOT / "telephony-assets" / "emime"
SYSTEMS = ("genuine", "CosyVoice 2", "F5-TTS", "GLM-TTS", "Qwen3-TTS")
SEEDS = (-1, 0, 1, 2, 3, 4)
ENDINGS = ("prefix", "continued", "faded")
LEVELS = ("quiet", "median", "reference")
VIEWS = [(level, end) for level in LEVELS for end in ENDINGS] + [("double", "prefix")]
N, M = 32000, 47376
QUIET, MEDIAN = -34.36349298589744, -27.61951372989128
TAPER = .5 + .5 * np.cos(np.pi * np.clip((np.arange(M) - N) / 160, 0, 1))


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(name, expected=None):
    """Verify source bytes before decoding. Keep all media out of Git."""
    path = CACHE / Path(name).name
    if path.is_file():
        data = path.read_bytes()
    else:
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "4", "--max-time", "120",
                                        "--max-filesize", "10000000", BASE + name])
    if expected and sha(data) != expected:
        raise ValueError(f"Wrong SHA-256 for {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def decode(data, system):
    x, rate = sf.read(io.BytesIO(data), dtype="float64")
    if x.ndim != 1 or rate != (96000 if system == "genuine" else 24000):
        raise ValueError("Unexpected source channels or sample rate")
    y = resample_poly(x, 16000, rate)[:M]
    if len(y) != M or not np.isfinite(y).all():
        raise ValueError("Invalid duration or samples")
    return y


def rms(x):
    return np.sqrt(np.mean(x * x))


def mixtures(x, pair):
    """Reuse the same Gaussian realization across all five recordings of a target."""
    for seed in SEEDS:
        if seed == -1:
            yield seed, np.zeros(M)
            continue
        key = int(sha(f"emime:{pair}:{seed}".encode())[:16], 16)
        raw = np.random.default_rng(key).standard_normal(M)
        yield seed, raw * (rms(x[:N]) / rms(raw[:N]) * 10 ** (-10 / 20))


def probes(x, pair):
    base = rms(x[:N])
    if not np.isfinite(base) or base <= 1e-5:
        raise ValueError("Unusable prefix")
    noises = list(mixtures(x, pair))
    # One fixed headroom factor across all views of the reference recording.
    peak = max(np.abs(source + n).max() for source in (x, x*TAPER) for _, n in noises)
    gains = dict(quiet=10**(QUIET/20)/base, median=10**(MEDIAN/20)/base,
                 reference=1/max(1., peak))
    gains["double"] = 2*gains["quiet"]
    for seed, n in noises:
        waves = dict(prefix=(x+n)[:N], continued=x+n, faded=x*TAPER+n)
        for level, end in VIEWS:
            y = np.asarray(waves[end] * gains[level], dtype="<f4")
            if not np.isfinite(y).all() or np.abs(y).max() > 1:
                raise ValueError("Invalid probe")
            yield (seed, level, end), y, gains[level]


def inputs(row):
    x = decode(fetch(row["file"], row["sha256"]), row["system"])
    views = {}
    for key, wave, _ in probes(x, row["pair"]):
        seed, level, end = key
        if end != "prefix" and not np.array_equal(wave[:N], views[seed, level, "prefix"]):
            raise ValueError("Changed two-second prefix")
        views[key] = wave
    return views


def run(args):
    if args.model == "aasist":
        import aasist_adapter  # Resolve the correct models package before protocol().
    protocol(args.pilot_repo)
    args.batch_size = 1 if args.model == "aasist" else 8
    score = setup_model(args)
    rows = [r for r in read_csv(OUT/"manifest.csv") if r["speaker"] == args.speaker]
    if not rows:
        raise ValueError("Unknown speaker")
    records = []
    for row in rows:
        views = inputs(row)
        for length in (N, M):
            keys = [k for k, x in views.items() if len(x) == length]
            batch = np.stack([views[k] for k in keys])
            z = score(batch)
            if z.shape != (len(keys),) or not np.isfinite(z).all():
                raise ValueError("Invalid scores")
            for (seed, level, end), wave, value in zip(keys, batch, z, strict=True):
                records.append(dict(clip=row["clip"], seed=seed, level=level, end=end,
                                    input_sha256=sha(wave.tobytes()), score=float(value)))
        print(args.model, row["clip"], len(records), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / f"{args.model}-{args.speaker}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("speaker")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--checkpoint", type=Path, default=Path("../model.safetensors"))
    p.add_argument("--out", type=Path, default=Path("runs/emime"))
    run(p.parse_args())
