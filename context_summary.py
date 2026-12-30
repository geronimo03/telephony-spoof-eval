"""Verify identical noisy prefixes and compare continuation versus duration."""
from collections import defaultdict
import argparse
import hashlib
from pathlib import Path

import numpy as np

from case_probes import context_batches, LENGTH, TARGET, sources
from case_summary import load_scores, write
from repeat_noise import MODELS, THRESHOLDS


def summarize(repo, archive, folder):
    x = sources(repo, archive)[0][TARGET]
    cache = {m: load_scores(folder, m) for m in MODELS}
    paired = {}
    snr = defaultdict(list)
    taper = .5 + .5 * np.cos(np.pi * np.clip((np.arange(len(x)) - LENGTH) / 160, 0, 1))
    signals = dict(prefix10=x[:LENGTH], last2_fixed=x[-LENGTH:], to2600_fixed=x[:41600],
                   full_fixed=x, full10=x, noise_tail=x*taper)
    prefixes = {}
    for uid, names, seeds, batch in context_batches(x):
        for name, seed, y in zip(names, seeds, batch, strict=True):
            key = uid, name, seed
            signal = signals[name]
            snr[name].append(10*np.log10(np.sum(signal**2) / np.sum((y-signal)**2)))
            digest = hashlib.sha256(y.tobytes()).hexdigest()
            if name in ("prefix10", "full_fixed", "noise_tail", "to2600_fixed"):
                prefix = hashlib.sha256(y[:LENGTH].tobytes()).hexdigest()
                if prefixes.setdefault(seed, prefix) != prefix:
                    raise ValueError(f"Inconsistent prefix for seed {seed}")
            values = []
            for m in MODELS:
                r = cache[m].pop(key)
                if digest != r["input_sha256"] or len(y) != int(r["samples"]):
                    raise ValueError(f"Input mismatch at {m} {key}")
                values.append(float(r["score"]))
            paired[name, seed] = values
    if any(cache.values()) or len(prefixes) != 60:
        raise ValueError("Unexpected context trials")
    out = folder / "results"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "context_scores.csv", "condition,seed,aasist,mms",
          ((name, seed, *paired[name, seed]) for name, seed in sorted(paired)))
    cuts = np.array([THRESHOLDS[m] for m in MODELS])
    rows = []
    for name in sorted({k for k, _ in paired}):
        z = np.array([paired[name, s] for s in range(60, 120)])
        start = np.array([paired["prefix10", s] for s in range(60, 120)])
        miss = z >= cuts
        rows.append((name, len(z), np.median(snr[name]), *miss.sum(axis=0), miss.all(axis=1).sum(),
                     *np.median(z - cuts, axis=0), *((start >= cuts) & ~miss).sum(axis=0),
                     *((start < cuts) & miss).sum(axis=0)))
    write(out / "context.csv", "condition,n,median_snr_db,aasist_miss,mms_miss,shared_miss,aasist_median_margin,"
          "mms_median_margin,aasist_corrected,mms_corrected,aasist_new,mms_new", rows)
    print(f"Verified {len(paired)} input pairs and {len(prefixes)} matched prefixes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--run", type=Path, default=Path("runs/context28266"))
    args = p.parse_args()
    summarize(args.pilot_repo, args.itw, args.run)
