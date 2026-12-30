"""Measure the genuine cohort and score paired ItW-10602 interventions on CPU."""
import argparse
import csv
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

from and_influence import TARGET, write
from repeat_noise import PILOT, ROOT, protocol, setup_model, test_rows

SR = 16000
N = 2 * SR
SPLIT = int(.9 * SR)
OUT = ROOT / "runs/case10602"
CONDITIONS = ("original", "double", "band8_matched", "mute_start",
              "shift_window", "stop_2_4k", "fade_end")


def design(followup):
    """Seed blocks are separate so original probe batches stay reproducible."""
    if followup:
        yield "mute_end", range(30)
        for name in ("original", "double", "mute_end"):
            yield name, range(30, 60)
    else:
        for name in CONDITIONS:
            yield name, range(30)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def match(x, reference):
    return x * (rms(reference) / rms(x))


def interventions(wave):
    """Change the source, restore its RMS, and only then mix in identical noise."""
    x = wave[:N]
    if len(wave) < SPLIT + N:
        raise ValueError("Need at least 2.9 seconds")
    out = {"original": x}
    out["band8_matched"] = resample_poly(resample_poly(x, 1, 2), 2, 1)
    t = np.arange(N)
    # Fade up over the last 10 ms of the first 900 ms.
    out["mute_start"] = x * (.5 - .5*np.cos(np.pi*np.clip((t-SPLIT+160)/160, 0, 1)))
    out["shift_window"] = wave[SPLIT:SPLIT+N]
    sos = butter(4, (2000, 4000), btype="bandstop", fs=SR, output="sos")
    out["stop_2_4k"] = sosfiltfilt(sos, x)
    out["fade_end"] = x * (.5 - .5*np.cos(np.pi*np.clip((N-1-t)/160, 0, 1)))
    # Fade down for 10 ms before removing the final 100 ms of source.
    out["mute_end"] = x * (.5 - .5*np.cos(np.pi*np.clip((N-1600-t)/160, 0, 1)))
    return {key: match(value, x) for key, value in out.items()}


def mixtures(sources, seed):
    x = sources["original"]
    key = int(hashlib.sha256(f"{seed}:{TARGET}".encode()).hexdigest()[:16], 16)
    z = np.random.default_rng(key).standard_normal(N)
    noise = z * np.sqrt(np.mean(x*x) / np.mean(z*z)) * 10**(-10/20)
    result = {k: (v + noise).astype("<f4") for k, v in sources.items()}
    result["double"] = 2 * result["original"]
    if any(not np.isfinite(y).all() or np.max(np.abs(y)) >= 1 for y in result.values()):
        raise ValueError("Invalid or out-of-range mixture")
    return result


def inputs(args):
    data = protocol(args.pilot_repo)
    selection = SimpleNamespace(itw=args.itw, seed=PILOT["seed"], limit=PILOT["limit"])
    with data.dataset(selection) as (rows, get):
        genuine = [r for r in test_rows(rows) if r["Label"] == "real"]
        ref = next(r for r in genuine if r["ID"] == TARGET)
        if len(genuine) != 45:
            raise ValueError("Wrong genuine cohort")
        for row in genuine:
            if args.action != "measure" and row != ref:
                continue
            wave, sr = sf.read(get(row), dtype="float32")
            if sr != SR or wave.ndim != 1 or not np.isfinite(wave).all():
                raise ValueError(row["ID"])
            wave /= max(1., float(np.abs(wave[:N]).max()))
            if row == ref:
                sources = interventions(wave.astype(float))
                for seed in range(60):
                    y = data.make_views(get(row), row, seed, 2)[-1]
                    if not np.array_equal(mixtures(sources, seed)["original"], y):
                        raise ValueError(f"Baseline input mismatch at seed {seed}")
            yield row["ID"], row["Speaker"] == ref["Speaker"], wave.astype(float)


def score_probes(args):
    # Each detector has a top-level 'models' package. Run them in separate processes.
    if args.action == "aasist":
        import aasist_adapter  # noqa: F401
    _, _, wave = next(inputs(args))
    args.model = args.action
    args.batch_size = 1 if args.action == "aasist" else 8
    score = setup_model(args)
    source = interventions(wave)
    start = time.monotonic()
    suffix = "_followup" if args.followup else ""
    file = args.out / (args.model + suffix + ".csv")
    with file.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("condition", "seed", "input_sha256", "score"))
        for name, seeds in design(args.followup):
            batch = np.stack([mixtures(source, s)[name] for s in seeds])
            values = score(batch)
            if values.shape != (30,) or not np.isfinite(values).all():
                raise ValueError("Invalid scores")
            for seed, y, value in zip(seeds, batch, values):
                writer.writerow((name, seed, hashlib.sha256(y.tobytes()).hexdigest(), float(value)))
            f.flush()
            print(args.model, name, round(float(np.median(values)), 5),
                  f"{time.monotonic()-start:.1f}s", flush=True)


def db(x):
    return 20 * np.log10(max(rms(x), 1e-12))


def features(wave):
    x = wave[:N]
    f, p = welch(x, SR, window="hann", nperseg=1600, noverlap=1440,
                 nfft=3200, detrend=False)
    p /= p.sum()
    energy = x @ x

    def share(part):
        return 100 * (part @ part) / energy

    return dict(duration_s=len(wave)/SR, samples=len(x), rms_dbfs=db(x),
                peak_dbfs=db(np.abs(x).max()), first_900ms_pct=share(x[:SPLIT]),
                first_900ms_dbfs=db(x[:SPLIT]),
                rest_dbfs=db(x[SPLIT:]) if len(x) > SPLIT else "",
                last_100ms_pct=share(x[-1600:]), last_100ms_dbfs=db(x[-1600:]),
                below_200_pct=100*p[f < 200].sum(),
                hz200_1000_pct=100*p[(f >= 200) & (f < 1000)].sum(),
                khz1_2_pct=100*p[(f >= 1000) & (f < 2000)].sum(),
                khz2_4_pct=100*p[(f >= 2000) & (f < 4000)].sum(),
                above_4k_pct=100*p[f >= 4000].sum(), centroid_hz=f @ p)


def measure(args):
    rows = []
    for uid, same, wave in inputs(args):
        rows.append(dict(id=uid, same_speaker=int(same), **features(wave)))
        if uid == TARGET:
            envelope = [dict(start_ms=i//16, rms_dbfs=db(wave[i:i+320]))
                        for i in range(0, N, 320)]
    write(args.out / "genuine.csv", rows)
    write(args.out / "envelope.csv", envelope)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "aasist", "mms"))
    p.add_argument("--itw", type=Path, required=True)
    p.add_argument("--pilot-repo", type=Path, default=ROOT.parent / "AntiDeepfake")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--followup", action="store_true", help="Score the tail and fresh noise checks")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.action == "mms" and not args.checkpoint:
        p.error("MMS requires --checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "measure":
        measure(args)
    else:
        score_probes(args)


if __name__ == "__main__":
    main()
