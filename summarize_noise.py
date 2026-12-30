"""Validate the two detectors' paired scores and report seed and speaker variation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare_mms import MATCHED, read, read_mms
from repeat_noise import (CONDITIONS, MODELS, PILOT, ROOT, SEEDS, THRESHOLDS,
                          make_batch, protocol, test_rows)


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split(","))
        writer.writerows(rows)


def load_trials(args, data):
    """Join by ID, verify every shared input, and separate controls from fresh draws."""
    control_hash, fresh_hash = hashlib.sha256(), hashlib.sha256()
    scores = {m: [] for m in MODELS}
    settings = {m: set() for m in MODELS}
    selection = SimpleNamespace(itw=args.itw, seed=PILOT["seed"], limit=PILOT["limit"])
    with data.dataset(selection) as (rows, get):
        trials = test_rows(rows)
        for row in trials:
            x = make_batch(data, get, row)
            control_hash.update(x[:8].tobytes())
            fresh_hash.update(x[8:].tobytes())
            digest = hashlib.sha256(x.tobytes()).hexdigest()
            for m in MODELS:
                path = args.run / m / (row["ID"] + ".npz")
                with np.load(path, allow_pickle=False) as item:
                    if item["model"].item() != m or item["digest"].item() != digest:
                        raise ValueError(f"Unpaired input or wrong model in {path}")
                    z = item["scores"].astype(np.float64)
                    if z.shape != (len(x),) or not np.isfinite(z).all():
                        raise ValueError(f"Bad scores in {path}")
                    scores[m].append(z)
                    settings[m].add((int(item["threads"]), int(item["batch_size"])))
    if control_hash.hexdigest() != PILOT["test_views_sha256"]:
        raise ValueError("Control waveforms differ from the original pilot")
    controls = {m: np.stack(scores[m])[:, :8] for m in MODELS}
    noisy = {m: np.stack(scores[m])[:, 8:].reshape(len(trials), len(SEEDS), len(CONDITIONS))
             for m in MODELS}
    runs = {m: [dict(threads=t, batch_size=b) for t, b in sorted(settings[m])] for m in MODELS}
    return trials, controls, noisy, fresh_hash.hexdigest(), runs


def check_controls(ref, trials, real, controls, metrics):
    """The prior seed is a replication check only. No threshold is refit."""
    paths = {"aasist": ROOT / "pilot/metrics.csv",
             "mms": ref / "pilot/results/frozen/metrics.csv"}
    fake_ids, misses = read_mms(ref)
    if fake_ids != {r["ID"] for r in trials if r["Label"] == "fake"}:
        raise ValueError("Different fake IDs from the original pilot")
    for m, path in paths.items():
        prior = read(path)
        if [r["condition"] for r in prior] != PILOT["conditions"]:
            raise ValueError("Different control conditions")
        for i, r in enumerate(prior):
            z = controls[m][:, i]
            wrong = (z >= THRESHOLDS[m]) != real
            eer, auc, _ = metrics._curve(real, z)
            actual = (wrong[real].mean(), wrong[~real].mean(), eer, auc, THRESHOLDS[m])
            expected = [float(r[k]) for k in ("false_alarm", "miss", "eer", "roc_auc", "threshold")]
            if not np.allclose(actual, expected, atol=1e-9, rtol=0):
                raise ValueError(f"Control metrics differ for {m} {r['condition']}: {actual}")
            if m == "mms" and r["condition"] in MATCHED:
                ids = {trials[j]["ID"] for j in np.flatnonzero(wrong & ~real)}
                if ids != misses[r["condition"]]:
                    raise ValueError("MMS control error identities changed")


def per_model(real, speakers, controls, noisy, metrics, out):
    per_seed, summary, paired, bandwidth = [], [], [], []
    for m in MODELS:
        for k, condition in enumerate(CONDITIONS):
            z = noisy[m][:, :, k]
            errors = (z >= THRESHOLDS[m]) != real[:, None]
            fa, miss = errors[real].sum(axis=0), errors[~real].sum(axis=0)
            eer, auc = np.array([metrics._curve(real, v)[:2] for v in z.T]).T
            for s, f, u, e, a in zip(SEEDS, fa, miss, eer, auc, strict=True):
                per_seed.append((m, condition, s, f, u, e, a))
            for name, values in (("false_alarm", fa / real.sum()), ("miss", miss / (~real).sum()),
                                 ("eer", eer), ("roc_auc", auc)):
                summary.append((m, condition, name, values.mean(), values.std(ddof=1),
                                values.min(), values.max()))

            # Compare noise to the same bandwidth without noise. Resample speakers
            # after reducing each recording to its mean change across matched draws.
            ref = "band8" if condition.startswith("band8") else "clean"
            base = (controls[m][:, PILOT["conditions"].index(ref)] >= THRESHOLDS[m]) != real
            for name, mask in (("false_alarm", real), ("miss", ~real)):
                before, after = base[mask], errors[mask]
                delta = after.mean(axis=1) - before
                bounds = metrics._interval(speakers[mask], delta, 2000, PILOT["seed"])
                paired.append((m, ref, condition, name, mask.sum(), before.sum(), after.sum(),
                               after[~before].sum(), (~after[before]).sum(), delta.mean(), *bounds))

        for snr in (10, 20):
            ref_k = CONDITIONS.index(f"snr{snr}")
            band_k = CONDITIONS.index(f"band8_snr{snr}")
            def wrong(k):
                return (noisy[m][:, :, k] >= THRESHOLDS[m]) != real[:, None]
            diff = wrong(band_k).astype(int) - wrong(ref_k)
            for metric, mask in (("miss", ~real), ("false_alarm", real)):
                delta = diff[mask]
                bandwidth.append((m, snr, metric, delta.size, (delta > 0).sum(),
                                  (delta < 0).sum(), delta.mean()))
    write(out / "bandwidth.csv", "model,snr_db,metric,n_trials,new_errors,corrected_errors,"
          "mean_rate_change", bandwidth)
    write(out / "by_seed.csv", "model,condition,seed,false_alarms,misses,eer,roc_auc", per_seed)
    write(out / "summary.csv", "model,condition,metric,mean,sd,min,max", summary)
    write(out / "paired.csv", "model,reference,condition,metric,n_clips,baseline_errors,"
          "errors_over_draws,new_errors,corrected_errors,mean_rate_change,ci_low,ci_high", paired)


def overlap(trials, real, controls, noisy, out):
    errors = {m: (noisy[m] >= THRESHOLDS[m]) != real[:, None, None] for m in MODELS}
    clean = {m: (controls[m][:, 0] >= THRESHOLDS[m]) != real for m in MODELS}
    subset = ~real & ~clean["aasist"] & ~clean["mms"]
    records, totals = [], []
    for k, cond in enumerate(CONDITIONS):
        a, b = (errors[m][:, :, k] for m in MODELS)
        for i, r in enumerate(trials):
            records.append((r["ID"], r["Label"], cond, int(clean["aasist"][i]), int(clean["mms"][i]),
                            a[i].sum(), b[i].sum(), (a[i] & b[i]).sum()))
        for group, mask in (("fake", ~real), ("fake_caught_by_both_clean", subset), ("real", real)):
            counts = [(x[mask]).sum() for x in (a & ~b, b & ~a, a & b, ~a & ~b)]
            totals.append((cond, group, mask.sum(), mask.sum() * len(SEEDS), *counts))
        write(out / f"scores_{cond}.csv", "id,seed,aasist,mms",
              ((r["ID"], s, noisy["aasist"][i, j, k], noisy["mms"][i, j, k])
               for i, r in enumerate(trials) for j, s in enumerate(SEEDS)))
    write(out / "by_recording.csv", "id,label,condition,clean_error_aasist,clean_error_mms,"
          "errors_aasist,errors_mms,errors_both", records)
    write(out / "overlap.csv", "condition,group,n_clips,n_trials,aasist_only_wrong,"
          "mms_only_wrong,both_wrong,both_correct", totals)
    write(out / "controls.csv", "id,label,condition,aasist,mms",
          ((r["ID"], r["Label"], c, controls["aasist"][i, k], controls["mms"][i, k])
           for i, r in enumerate(trials) for k, c in enumerate(PILOT["conditions"])))


def main(args):
    data = protocol(args.pilot_repo)
    from experiments.telephony import evaluate_robustness as metrics
    trials, controls, noisy, digest, settings = load_trials(args, data)
    ref = args.pilot_repo / "experiments/telephony"
    original = json.loads((ref / "pilot/run.json").read_text())
    real = np.array([r["Label"] == "real" for r in trials])
    speakers = np.array([r["Speaker"] for r in trials])
    check_controls(ref, trials, real, controls, metrics)
    out = args.run / "results"
    out.mkdir(parents=True, exist_ok=True)
    per_model(real, speakers, controls, noisy, metrics, out)
    overlap(trials, real, controls, noisy, out)
    meta = dict(pilot_commit=PILOT["pilot_commit"], protocol_sha256=PILOT["protocol_sha256"],
                split_seed=PILOT["seed"], control_seed=PILOT["seed"], noise_seeds=SEEDS,
                n_clips=len(real), n_real=int(real.sum()), n_fake=int((~real).sum()),
                speakers=len(set(speakers)), conditions=CONDITIONS, max_seconds=PILOT["max_seconds"],
                inference=settings,
                checkpoint_sha256=dict(aasist=PILOT["checkpoint_sha256"], mms=original["checkpoint_sha256"]),
                thresholds=THRESHOLDS, control_sha256=PILOT["test_views_sha256"],
                fresh_sha256=digest, bootstrap=2000, bootstrap_seed=PILOT["seed"],
                scores_per_model=int(noisy["aasist"].size))
    (out / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"Verified controls and wrote results to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    parser.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    parser.add_argument("--run", type=Path, default=Path("runs/noise30"))
    main(parser.parse_args())
