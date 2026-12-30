"""How much does ItW-10602 influence the fitted AND rule at 16 kHz, 10 dB?

This is an in-sample sensitivity analysis of the published noise30 scores.
A positive means "fake". All decisions use strict < on a genuine score.
Run with Python 3.10+ and NumPy. No audio or model checkpoints are needed.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TARGET = "ItW-10602"
CAP = 64  # FP count of the original clean-development MMS rule on these draws


def fit(m, a, fake, cap):
    """Return (standalone MMS, AND MMS, AND AASIST) cutoffs maximizing TP.

    Search every distinct genuine AASIST score and +inf. Between two such
    cutoffs, raising the cutoff to the next genuine score cannot add an FP
    under strict <. For any given AASIST cutoff, the first disallowed genuine
    MMS score among the remaining candidates gives the widest feasible gate.
    Equality excludes the entire tied group. Prefer the least restrictive
    AASIST gate on TP ties, so +inf (MMS alone) always wins a tie.
    """
    m, a, y = np.asarray(m, float), np.asarray(a, float), np.asarray(fake)
    if m.ndim != 1 or m.shape != a.shape or m.shape != y.shape:
        raise ValueError("Expected three equally sized vectors")
    if not (np.isfinite(m).all() and np.isfinite(a).all() and np.isin(y, [0, 1]).all()):
        raise ValueError("Expected finite scores and binary labels")
    if not (0 < y.sum() < len(y)):
        raise ValueError("Both genuine and fake trials are required")
    if (isinstance(cap, (bool, np.bool_)) or not isinstance(cap, (int, np.integer))
            or not 0 <= cap <= len(y) - y.sum()):
        raise ValueError("FP cap must be an integer between zero and the genuine count")

    order = np.argsort(m)
    m, a, y = m[order], a[order], y[order].astype(bool)
    real_m, real_a = m[~y], a[~y]
    fake_m, fake_a = m[y], a[y]
    standalone = real_m[cap] if cap < len(real_m) else np.inf
    best_m, best_a = standalone, np.inf
    best_tp = np.count_nonzero(fake_m < standalone)
    for ta in np.unique(real_a)[::-1]:
        candidates = real_m[real_a < ta]
        tm = candidates[cap] if cap < len(candidates) else np.inf
        tp = np.count_nonzero((fake_m < tm) & (fake_a < ta))
        if tp > best_tp:
            best_tp, best_m, best_a = tp, tm, ta
    return float(standalone), float(best_m), float(best_a)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(folder):
    """Require exactly one score pair per ID and fresh seed. Use controls only for labels."""
    cfg = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    seeds = cfg["noise_seeds"]
    if seeds != list(range(30)) or cfg["control_seed"] != 1234:
        raise ValueError("Expected noise30 seeds 0-29 and control seed 1234")
    labels = {}
    for r in read(folder / "controls.csv"):
        if not r["id"] or labels.setdefault(r["id"], r["label"]) != r["label"]:
            raise ValueError("Missing ID or inconsistent control labels")
    if Counter(labels.values()) != {"real": 45, "fake": 27} or labels.get(TARGET) != "real":
        raise ValueError("Expected 45 genuine clips including ItW-10602, and 27 fakes")
    scores = {}
    for r in read(folder / "scores_snr10.csv"):
        key = (r["id"], int(r["seed"]))
        pair = (float(r["mms"]), float(r["aasist"]))
        if key in scores or not np.isfinite(pair).all():
            raise ValueError(f"Duplicate or nonfinite trial {key}")
        scores[key] = pair
    if scores.keys() != {(uid, seed) for uid in labels for seed in seeds}:
        raise ValueError("Missing or unexpected (id, seed) in scores_snr10.csv")
    ids = np.array([uid for uid, seed in scores])
    fake = np.array([labels[uid] == "fake" for uid in ids])
    m, a = np.array(list(scores.values())).T
    t = cfg["thresholds"]
    fixed = (float(t["mms"]), float(t["mms"]), float(t["aasist"]))
    if not np.isfinite(fixed).all() or np.count_nonzero(~fake & (m < fixed[0])) != CAP:
        raise ValueError("Original cutoffs or reference FP count inconsistent with noise30")
    return ids, m, a, fake, fixed


def predictions(m, a, cuts):
    t, tm, ta = cuts
    base, loose = m < t, m < tm
    return base, loose, loose & (a < ta)


def compare(m, a, fake, cap, cuts=None):
    """Compare aligned trials. An empty cap denotes evaluation without refitting."""
    if cuts is None:
        cuts = fit(m, a, fake, cap)
    base, loose, both = predictions(m, a, cuts)
    return dict(n_real=(~fake).sum(), n_fake=fake.sum(), cap=cap,
                mms_lt=cuts[0], and_mms_lt=cuts[1], and_aasist_lt=cuts[2],
                mms_tp=base[fake].sum(), mms_fp=base[~fake].sum(),
                loose_tp=loose[fake].sum(), loose_fp=loose[~fake].sum(),
                and_tp=both[fake].sum(), and_fp=both[~fake].sum(),
                delta_tp=both[fake].sum()-base[fake].sum(),
                gained_tp=(both & ~base & fake).sum(), lost_tp=(base & ~both & fake).sum(),
                delta_fp=both[~fake].sum()-base[~fake].sum())


def recording_rows(ids, m, a, fake, cuts):
    """Counts are flags, i.e. FPs on genuine recordings and TPs on fakes."""
    base, loose, both = predictions(m, a, cuts)
    for uid in np.unique(ids):
        keep = ids == uid
        yield dict(id=uid, label="fake" if fake[keep][0] else "real",
                   mms_median=float(np.median(m[keep])), aasist_median=float(np.median(a[keep])),
                   mms_flags=base[keep].sum(), loose_flags=loose[keep].sum(),
                   and_flags=both[keep].sum(), vetoes=(keep & loose & ~both).sum(),
                   gained_flags=(keep & both & ~base).sum(), lost_flags=(keep & base & ~both).sum())


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder, out):
    ids, m, a, fake, fixed = load(folder)
    matched = fit(m, a, fake, CAP)
    _, loose, both = predictions(m, a, matched)
    target = ids == TARGET
    veto = target & loose & ~both
    samples = {"full": np.ones(len(ids), bool), "without_target": ~target}

    def proportional(keep):
        # Round down to respect the reference FPR on the smaller genuine cohort.
        return int((keep & ~fake).sum() * CAP // (~fake).sum())

    def result(keep, cap=None, cuts=None):
        return compare(m[keep], a[keep], fake[keep], cap, cuts)

    points, sensitivity = [], []
    for name, keep in samples.items():
        points.append(dict(sample=name, policy="clean_dev", **result(keep, cuts=fixed)))
        if name == "without_target":
            points.append(dict(sample=name, policy="frozen_full_fit", **result(keep, cuts=matched)))
        for cap in range(55, 71):
            row = result(keep, cap)
            sensitivity.append(dict(sample=name, **row))
            if cap == proportional(keep):
                points.append(dict(sample=name, policy="fit_proportional", **row))
            elif cap == CAP:
                points.append(dict(sample=name, policy="fit_same_count", **row))

    # Deliberately post hoc: separate the target rows vetoed at the full fit
    # from its other rows. These subsets do not constitute held-out data.
    for name, keep in [("omit_target_vetoes", ~veto), ("omit_target_other", ~target | veto)]:
        points.append(dict(sample=name, policy="fit_proportional", **result(keep, proportional(keep))))

    deletions = []
    for uid in np.unique(ids[~fake]):
        keep = ids != uid
        deletions.append(dict(omitted_id=uid, **result(keep, proportional(keep))))
    deletions.sort(key=lambda r: (r["delta_tp"], r["omitted_id"]))

    out.mkdir(parents=True, exist_ok=True)
    write(out / "operating_points.csv", points)
    write(out / "deletions.csv", deletions)
    write(out / "cap_sensitivity.csv", sensitivity)
    write(out / "by_recording.csv", list(recording_rows(ids, m, a, fake, matched)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "noise30")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "case10602")
    args = parser.parse_args()
    analyze(args.data_dir, args.out)
    print(f"Wrote four score-analysis tables to {args.out}")
