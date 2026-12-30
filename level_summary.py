"""Pair the same speaker group's original, quiet and median-level scores."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from case_probes import level_batches, TARGET
from case_summary import load_scores, read, write
from repeat_noise import ROOT, MODELS, THRESHOLDS


def summarize(repo, archive, folder):
    pilot = ROOT / "noise30"
    clean = {r["id"]: r for r in read(pilot / "controls.csv") if r["condition"] == "clean"}
    original = {(r["id"], int(r["seed"])): r for r in read(pilot / "scores_snr10.csv")}
    original.update({(uid, -1): row for uid, row in clean.items()})
    cache = {m: load_scores(folder, m) for m in MODELS}
    paired = {}
    for uid, names, seeds, batch in level_batches(repo, archive):
        for name, seed, x in zip(names, seeds, batch, strict=True):
            key = uid, name, seed
            digest = hashlib.sha256(x.tobytes()).hexdigest()
            scores = []
            for m in MODELS:
                row = cache[m].pop(key)
                if int(row["samples"]) != len(x) or row["input_sha256"] != digest:
                    raise ValueError(f"Different audio at {m} {key}")
                z = float(row["score"])
                if name == "original":
                    ref = float(original[uid, seed][m])
                    if abs(ref-z) > .005 or (ref >= THRESHOLDS[m]) != (z >= THRESHOLDS[m]):
                        raise ValueError(f"Original control drift {m} {key}: {ref} vs {z}")
                scores.append(z)
            paired[key] = scores
    if any(cache.values()):
        raise ValueError("Unexpected inputs")

    out = folder / "results"
    out.mkdir(exist_ok=True, parents=True)
    write(out / "level_scores.csv", "id,label,level,seed,aasist,mms",
          ((uid, clean[uid]["label"], label, seed, *paired[uid, label, seed])
           for uid, label, seed in sorted(paired)))
    cuts = np.array([THRESHOLDS[m] for m in MODELS])
    rows = []
    for group in ("target", "other_fake", "real"):
        ids = sorted({uid for uid, _, _ in paired if
                      ("target" if uid == TARGET else "other_fake" if clean[uid]["label"] == "fake"
                       else "real") == group})
        for condition, seeds in (("clean", [-1]), ("white10", range(30))):
            for name in ("original", "quiet", "median"):
                scores = np.array([paired[uid, name, s] for uid in ids for s in seeds])
                errors = (scores >= cuts) != (group == "real")
                rows.append((group, condition, name, len(ids), len(scores), *errors.sum(axis=0),
                            *np.median(scores - cuts, axis=0)))
    write(out / "levels.csv", "group,condition,level,clips,trials,aasist_errors,mms_errors,"
          "aasist_median_margin,mms_median_margin", rows)
    print(f"Verified {len(paired)} paired inputs including {len(paired)//3} original controls.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--run", type=Path, default=Path("runs/levels28266"))
    args = p.parse_args()
    summarize(args.pilot_repo, args.itw, args.run)
