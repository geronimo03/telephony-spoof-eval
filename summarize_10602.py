"""Pair ItW-10602 scores, hold cutoffs fixed for probes, and audit target-only refits."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from and_influence import CAP, ROOT, TARGET, compare, fit, load, predictions, read, write
from probe_10602 import OUT, N, design


def blocks():
    for followup in (False, True):
        yield from design(followup)


def index(rows, columns):
    pairs = {}
    for row in rows:
        key = row["condition"], int(row["seed"])
        digest = row["input_sha256"]
        values = tuple(float(row[c]) for c in columns)
        if (key in pairs or len(digest) != 64 or len(bytes.fromhex(digest)) != 32
                or not np.isfinite(values).all()):
            raise ValueError(f"Invalid or duplicate trial {key}")
        pairs[key] = (digest, *values)
    expected = {(name, s) for name, seeds in blocks() for s in seeds}
    if pairs.keys() != expected:
        raise ValueError("Incomplete or unexpected condition/seed grid")
    return pairs


def join(run):
    def one(model):
        rows = read(run / f"{model}.csv") + read(run / f"{model}_followup.csv")
        return index(rows, ("score",))

    a, m = one("aasist"), one("mms")
    rows = []
    for key in a:
        if a[key][0] != m[key][0]:
            raise ValueError(f"Unpaired model inputs for {key}")
        rows.append(dict(condition=key[0], seed=key[1], input_sha256=a[key][0],
                         aasist=a[key][1], mms=m[key][1]))
    return rows


def acoustic_summary(rows, ids, m, a):
    target = next(r for r in rows if r["id"] == TARGET)
    if len(rows) != 45 or {r["id"] for r in rows} != set(ids):
        raise ValueError("Genuine cohort does not match noise30")
    medians = {uid: (np.median(m[ids == uid]), np.median(a[ids == uid]))
               for uid in set(ids)}
    others = [r for r in rows if r["id"] != TARGET]
    groups = {
        "other_real": others,
        "same_speaker": [r for r in others if int(r["same_speaker"])],
        "full_2s": [r for r in others if int(r["samples"]) == N],
        "same_speaker_2s": [r for r in others if int(r["samples"]) == N and int(r["same_speaker"])],
    }
    output = []
    for feature in target:
        if feature in ("id", "same_speaker", "samples"):
            continue
        ref = float(target[feature])
        for group, subset in groups.items():
            valid = [r for r in subset if r[feature] != ""]
            arr = np.array([float(r[feature]) for r in valid])
            scores = np.array([medians[r["id"]] for r in valid])
            # One observation per other recording. These exploratory rank
            # associations are descriptive only. Clips share speakers.
            output.append(dict(measure=feature, target=ref, comparison=group, n_others=len(arr),
                               other_median=np.median(arr), rank_low_first=1+sum(arr < ref),
                               rho_mms=spearmanr(arr, scores[:, 0])[0],
                               rho_aasist=spearmanr(arr, scores[:, 1])[0]))
    return output


def summarize(rows, cohort, out):
    pairs = index(rows, ("mms", "aasist"))

    def vectors(name, seeds):
        return np.array([pairs[name, s][1:] for s in seeds]).T

    ids, m, a, fake, fixed = load(ROOT / "noise30")
    cuts = fit(m, a, fake, CAP)
    seeds = [int(r["seed"]) for r in read(ROOT / "noise30/scores_snr10.csv") if r["id"] == TARGET]
    which = ids == TARGET
    orig_m, orig_a = vectors("original", seeds)
    # An original trial is exactly the fitted standalone MMS cutoff. A tiny
    # CPU difference can change that tie, so retain published scores for the
    # original deletion study and report local repetitions separately here.
    errors = np.abs(np.array([orig_m - m[which], orig_a - a[which]])).max(axis=1)
    print("Max absolute baseline error [MMS, AASIST]", errors)
    if max(errors) > 1e-3:
        raise ValueError("Check baseline parity before interpreting probes")
    for x, ref, t in [(orig_m, m[which], fixed[0]), (orig_a, a[which], fixed[2]),
                      (orig_m, m[which], cuts[1]), (orig_a, a[which], cuts[2])]:
        if not np.array_equal(x < t, ref < t):
            raise ValueError("A clean-dev or AND component baseline decision changed")

    responses, refits = [], []
    for name, block in blocks():
        mm, aa = vectors(name, block)
        m0, a0 = vectors("original", block)
        _, loose, both = predictions(mm, aa, cuts)
        _, loose0, both0 = predictions(m0, a0, cuts)
        row = dict(condition=name, first_seed=block.start, n=len(block),
                   mms_median=np.median(mm), aasist_median=np.median(aa),
                   mms_median_change=np.median(mm-m0), aasist_median_change=np.median(aa-a0),
                   clean_dev_mms_fp=sum(mm < fixed[0]), clean_dev_aasist_fp=sum(aa < fixed[2]),
                   clean_dev_and_fp=sum((mm < fixed[0]) & (aa < fixed[2])),
                   loose_mms_fp=sum(loose), aasist_flags=sum(aa < cuts[2]),
                   vetoes=sum(loose & ~both), and_fp=sum(both),
                   loose_fp_added=sum(loose & ~loose0), loose_fp_removed=sum(~loose & loose0),
                   and_fp_added=sum(both & ~both0), and_fp_removed=sum(~both & both0))
        responses.append(row)
        if block.start != 0:
            continue
        # Refit using 30 replacements, never adding these as extra observations.
        # Preserve exact seed alignment even if noise30 is shuffled.
        new_m, new_a = vectors(name, seeds)
        for component in ("both", "aasist_only", "mms_only"):
            x, z = m.copy(), a.copy()
            x[which] = orig_m if component == "aasist_only" else new_m
            z[which] = orig_a if component == "mms_only" else new_a
            refits.append(dict(condition=name, changed=component, **compare(x, z, fake, CAP)))

    out.mkdir(parents=True, exist_ok=True)
    write(out / "acoustics.csv", acoustic_summary(cohort, ids[~fake], m[~fake], a[~fake]))
    write(out / "responses.csv", responses)
    write(out / "replacement.csv", refits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=OUT)
    p.add_argument("--published", action="store_true", help="Use the committed, joined scores")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    src = ROOT / "case10602" if args.published else args.run
    rows = read(src / "probes.csv") if args.published else join(src)
    summarize(rows, read(src / "genuine.csv"), args.out)
    if not args.published:
        write(args.out / "probes.csv", rows)


if __name__ == "__main__":
    main()
