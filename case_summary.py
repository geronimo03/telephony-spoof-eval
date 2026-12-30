"""Validate paired trial files and write the ItW-28266 acoustic case study tables."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import welch

from case_probes import LENGTH, SR, TARGET, batches, neighbors, power, profile, sources
from repeat_noise import MODELS, ROOT, THRESHOLDS


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split(","))
        w.writerows(rows)


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-15))


def acoustic_features(x):
    f, p, _ = profile(x)
    frames = np.lib.stride_tricks.sliding_window_view(x, 320)[::160]
    levels = db(np.mean(frames ** 2, axis=1))
    return [len(x)/SR, db(power(x)), db(np.max(x**2)),
            10 * int(np.argmax(levels >= levels.max()-35)),
            p[f < 200].sum(), p[(f >= 200) & (f < 1000)].sum(), p[f >= 4000].sum(),
            p @ f, f[np.searchsorted(np.cumsum(p), .99)]]


def pilot(out, audio, speakers):
    old = ROOT / "noise30"
    clean = {r["id"]: r for r in read(old / "controls.csv") if r["condition"] == "clean"}
    rows = {db: read(old / f"scores_snr{db}.csv") for db in (10, 20)}
    comparisons = []
    for uid, wave in audio.items():
        values = [uid, int(speakers[uid] == speakers[TARGET]), *acoustic_features(wave[:LENGTH])]
        for m in MODELS:
            margin = float(clean[uid][m]) - THRESHOLDS[m]
            values.append(margin)
            for level in (20, 10):
                noisy = np.array([float(r[m]) for r in rows[level] if r["id"] == uid])
                if len(noisy) != 30:
                    raise ValueError("Missing reference scores")
                values.extend([np.median(noisy) - float(clean[uid][m]),
                               int(np.sum(noisy >= THRESHOLDS[m]))])
        comparisons.append(values)
    write(out / "fake_cohort.csv", "id,same_speaker_group,seconds,rms_dbfs,peak_dbfs,"
          "onset_ms,share_below_200,share_200_1000,share_above_4k,centroid_hz,rolloff99_hz,"
          "aasist_margin,aasist_shift20,aasist_miss20,aasist_shift10,aasist_miss10,"
          "mms_margin,mms_shift20,mms_miss20,mms_shift10,mms_miss10", comparisons)
    return {(r["id"], "white"+str(level), int(r["seed"])): r
            for level in rows for r in rows[level]} | {(k, "clean", -1): v for k, v in clean.items()}


def band_power(x):
    f, p = welch(x, SR, window="hann", nperseg=1600, noverlap=1440, nfft=3200, detrend=False)
    return np.array([p[(f >= lo) & (f < hi)].sum() for lo, hi in
                     [(0, 200), (200, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]])


def load_scores(folder, model):
    found = {}
    for path in sorted(folder.glob(f"{model}-*.csv")):
        for r in read(path):
            key = (r["id"], r["condition"], int(r["seed"]))
            if key in found or not np.isfinite(float(r["score"])):
                raise ValueError(f"Duplicate or nonfinite score {key}")
            found[key] = r
    return found


def pair_scores(folder, audio, peers, reference):
    scores = {m: load_scores(folder, m) for m in MODELS}
    paired, snrs = {}, []
    original = audio[TARGET][:LENGTH]
    for start, stop in ((0, 30), (30, 60)):
        for uid, names, seeds, batch in batches(audio, peers, start, stop):
            for name, seed, y in zip(names, seeds, batch, strict=True):
                key = (uid, name, seed)
                digest = hashlib.sha256(y.tobytes()).hexdigest()
                values = []
                for m in MODELS:
                    r = scores[m].pop(key)
                    if int(r["samples"]) != len(y) or r["input_sha256"] != digest:
                        raise ValueError(f"Input mismatch for {m} {key}")
                    z = float(r["score"])
                    if key in reference:
                        old = float(reference[key][m])
                        if abs(z-old) > .005 or (z >= THRESHOLDS[m]) != (old >= THRESHOLDS[m]):
                            raise ValueError(f"Control drift for {m} {key}: {old} vs {z}")
                    values.append(z)
                paired[key] = values
                if uid == TARGET and name == "white10":
                    snrs.append(db(band_power(original) / band_power(y - original)))
    if any(scores.values()):
        raise ValueError("Unexpected scores")
    return paired, np.median(snrs, axis=0)


def report(out, paired, snrs):
    write(out / "scores.csv", "id,condition,seed,aasist,mms",
          ((*key, *paired[key]) for key in sorted(paired)))
    rows = []
    cuts = np.array([THRESHOLDS[m] for m in MODELS])
    for uid, name in sorted({key[:2] for key in paired}):
        seeds = sorted(s for k, c, s in paired if k == uid and c == name)
        for split, group in (("all", seeds), ("0-29", seeds[:30]), ("30-59", seeds[30:])):
            if split != "all" and len(seeds) != 60:
                continue
            z = np.array([paired[uid, name, s] for s in group])
            base = np.array([paired[uid, "white10" if s >= 0 else "clean", s] for s in group])
            miss = z >= cuts
            shared = miss.all(axis=1)
            values = [uid, name, split, len(group), *miss.sum(axis=0), shared.sum(),
                      *np.median(z-cuts, axis=0), *np.median(z-base, axis=0),
                      *((base >= cuts) & ~miss).sum(axis=0), *((base < cuts) & miss).sum(axis=0)]
            rows.append(values)
    write(out / "conditions.csv", "id,condition,seeds,n,aasist_miss,mms_miss,shared_miss,"
          "aasist_median_margin,mms_median_margin,aasist_median_delta,mms_median_delta,"
          "aasist_corrected,mms_corrected,aasist_new,mms_new", rows)
    write(out / "band_snr.csv", "low_hz,high_hz,median_snr_db",
          zip([0, 200, 1000, 2000, 4000], [200, 1000, 2000, 4000, 8000], snrs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--run", type=Path, default=Path("runs/case28266"))
    args = p.parse_args()
    audio, speakers = sources(args.pilot_repo, args.itw)
    out = args.run / "results"
    out.mkdir(exist_ok=True, parents=True)
    ref = pilot(out, audio, speakers)
    paired, snrs = pair_scores(args.run, audio, neighbors(audio, speakers), ref)
    report(out, paired, snrs)
    print(f"Verified {len(paired)} paired inputs and {len(ref.keys() & paired.keys())} pilot controls.")
