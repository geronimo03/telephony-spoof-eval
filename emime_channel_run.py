"""Audit, score or summarize the locked EMIME channel extension from the repo root."""
import argparse
import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf

from emime_channels import CELLS, SEEDS, render, views_for_arm
from emime_probes import CACHE, MODELS, OUT, ROOT, decode, fetch, read_csv, sha, write_csv
from emime_summary import load, manifest
from repeat_noise import PILOT, THRESHOLDS, protocol, setup_model

BASE = "f37b6a6cd85236bcf8faf8cdc72f2f044280c545"
LOCK = {
    "emime/manifest.csv": "2e22ebc583f098cc35636dfb62762fbd781e75ec7f075b1f2b32ba48134409f2",
    "emime/inputs.csv": "8d4de1798e04159c234a8cb2b04ed3a35bd52b3c9d3461294a5c7d4d357fa000",
    "emime_probes.py": "90f4fc84e13e0e9988ab5965d1bb8f0faef42f5f4f031dd2e8c27712e8513c4f",
    "emime_summary.py": "101322e4a6a2977d0edac8b0a2c49cce138c87185236359cdbec4c66cf25d071",
    "repeat_noise.py": "8cd7ce3a712b484f21f44024979b71e3185137531d1ea056d83e57861e78ae90",
    "aasist_adapter.py": "86097b158e952f587901260f0e31f5d8090ad0a101fd6cc9009d2b2115ff85ca",
    "pilot/run.json": "90cae9117bb0453047e1bc65d306b8982a315cf17491f933b37223c91135a266",
}
KEY = ("clip", "seed", "arm", "channel", "level", "end")
EXTENSION = ("emime_g711.py", "emime_channels.py", "emime_channel_run.py",
             "emime_channel_stats.py")


def locked():
    for name, expected in LOCK.items():
        if sha((ROOT/name).read_bytes().replace(b"\r\n", b"\n")) != expected:
            raise ValueError(f"Changed upstream input {name}. Compare to {BASE}")
    speakers = manifest()
    hashes = {r["clip"]: r["sha256"] for r in read_csv(OUT/"inputs.csv")}
    if hashes.keys() != {r["clip"] for rows in speakers.values() for r in rows}:
        raise ValueError("Digest manifest mismatch")
    return speakers, hashes


def grid(rows):
    return {(r["clip"], s, arm, channel, l, e)
            for r in rows for arm, channel in CELLS for l, e in views_for_arm(arm)
            for s in (SEEDS[:1] if arm == "clean" else SEEDS[1:])}


def keyed(records, rows, model=None):
    """Reject incomplete speaker partitions, duplicate keys and nonfinite scores."""
    index = {}
    for r in records:
        k = tuple(int(r[f]) if f == "seed" else r[f] for f in KEY)
        h = r["input_sha256"]
        if len(h) != 64 or len(bytes.fromhex(h)) != 32 or k in index:
            raise ValueError(f"Bad digest or duplicate key {k}")
        if model is not None and (r["model"] != model or not np.isfinite(float(r["score"]))):
            raise ValueError(f"Bad model or score at {k}")
        index[k] = r
    if index.keys() != grid(rows):
        raise ValueError("Incomplete or unexpected trial grid")
    return index


def score_clip(views, model, scorer, batch_size):
    """Deduplicate bit-identical inputs within clip. Never pad across lengths."""
    pending = defaultdict(list)
    values, rows, seen = {}, [], set()

    def flush(batch):
        z = np.asarray(scorer(np.stack([wav for _, wav in batch])))
        if z.shape != (len(batch),) or not np.isfinite(z).all():
            raise ValueError("Invalid detector scores")
        for (h, _), score in zip(batch, z, strict=True):
            values[h] = float(score)
        batch.clear()

    for fields, wave, meta in views:
        h = meta["input_sha256"]
        rows.append(dict(**fields, model=model, input_sha256=h))
        if h in seen:
            continue
        seen.add(h)
        batch = pending[len(wave)]
        batch.append((h, wave))
        if len(batch) == batch_size:
            flush(batch)
    for batch in pending.values():
        if batch:
            flush(batch)
    for row in rows:
        row["score"] = values[row["input_sha256"]]
    return rows


def views_for(row, digest, cache_only):
    path = CACHE/Path(row["file"]).name
    if cache_only and not path.is_file():
        raise FileNotFoundError(path)
    x = decode(fetch(row["file"], row["sha256"]), row["system"])
    for key, wave, meta in render(x, row["pair"], digest):
        yield dict(zip(KEY, (row["clip"], *key), strict=True)), wave, meta


def metadata():
    return dict(base=BASE, thresholds=THRESHOLDS, pilot_commit=PILOT["pilot_commit"],
                scripts={n: sha((ROOT/n).read_bytes()) for n in EXTENSION},
                python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, soundfile=sf.__version__,
                libsndfile=sf.__libsndfile_version__)


def save_part(path, records, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    write_csv(tmp, records)
    receipt = dict(info, file_sha256=sha(tmp.read_bytes()))
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


def read_part(path, rows, model=None):
    info = json.loads(path.with_suffix(".json").read_text())
    if info.pop("file_sha256") != sha(path.read_bytes()):
        raise ValueError(f"File changed since generation: {path}")
    expected = metadata()
    if any(info[k] != expected[k] for k in ("base", "scripts", "thresholds", "pilot_commit")):
        raise ValueError(f"Run definition mismatch: {path}")
    return keyed(read_csv(path), rows, model), info


def check_pilot(repo):
    """Verify provenance before importing the external detector implementation."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != PILOT["pilot_commit"]:
        raise ValueError("Wrong AntiDeepfake revision. See emime/REPRODUCE.md")
    if git("diff", "HEAD", "--name-only", "--", "models", "experiments/telephony"):
        raise ValueError("Tracked pilot code differs from its pinned revision")


def produce(args, speakers, hashes):
    scorer, info = None, metadata()
    if args.action == "score":
        # Only this explicit subcommand imports PyTorch or loads either checkpoint.
        check_pilot(args.pilot_repo)
        if args.model == "aasist":
            import aasist_adapter  # noqa: F401  resolve local models first
        protocol(args.pilot_repo)
        args.batch_size = 1 if args.model == "aasist" else 8
        scorer = setup_model(args)
        import torch
        info.update(model=args.model, batch_size=args.batch_size,
                    threads=args.threads, torch=torch.__version__)
    for name, rows in speakers.items():
        if args.speaker and name != args.speaker:
            continue
        records = []
        for row in rows:
            views = views_for(row, hashes[row["clip"]], args.cache_only)
            if scorer is None:
                records.extend(dict(**fields, **meta) for fields, _, meta in views)
            else:
                records.extend(score_clip(views, args.model, scorer, args.batch_size))
            print(args.action, name, row["clip"], len(records), flush=True)
        kind = args.model if scorer is not None else "audit"
        keyed(records, rows, args.model if scorer is not None else None)
        save_part(args.out/kind/f"{name}.csv", records, info)


def combine(audit, parts):
    """Independent audit is the reference. Both detectors must see those bytes."""
    if set(parts) != set(MODELS) or any(part.keys() != audit.keys() for part in parts.values()):
        raise ValueError("Mismatched detector partitions")
    scores = {}
    for key, r in audit.items():
        if any(part[key]["input_sha256"] != r["input_sha256"] for part in parts.values()):
            raise ValueError(f"Detector input mismatch at {key}")
        scores[key] = {model: float(parts[model][key]["score"]) for model in MODELS}
    return scores


def qc_rows(audit, rows):
    """Descriptive SNR ranges by class, never used to select clips."""
    systems = {r["clip"]: r["system"] for r in rows}
    for key, r in audit.items():
        clip, _, arm, channel, level, end = key
        group = "genuine" if systems[clip] == "genuine" else "clones"
        yield (group, arm, channel, level, end), r


def summarize_qc(groups):
    for (group, arm, channel, level, end), items in groups.items():
        row = dict(group=group, arm=arm, channel=channel, level=level, end=end,
                   trials=len(items), max_peak=max(float(r["peak"]) for r in items),
                   over_fs_trials=sum(int(r["over_fs"]) > 0 for r in items),
                   saturation_trials=sum(int(r["pcm_saturated"]) > 0 or
                                         int(r["clean_pcm_saturated"]) > 0 for r in items))
        for field in ("clean_prefix_dbfs", "prefix_snr_db", "full_snr_db"):
            vals = [float(r[field]) for r in items if r[field] != ""]
            bounds = np.percentile(vals, [0, 50, 100]) if vals else ("", "", "")
            for label, value in zip(("min", "median", "max"), bounds, strict=True):
                row[f"{field}_{label}"] = value
        yield row


def analyze(folder, speakers):
    from emime_channel_stats import summarize
    scores, configs, parity = {}, {}, []
    groups = defaultdict(list)
    for name, rows in speakers.items():
        parts = {}
        for kind in ("audit", *MODELS):
            model = None if kind == "audit" else kind
            data, info = read_part(folder/kind/f"{name}.csv", rows, model)
            if configs.setdefault(kind, info) != info:
                raise ValueError(f"Mixed run settings in {kind}")
            parts[kind] = data
        audit = parts.pop("audit")
        for k, r in qc_rows(audit, rows):
            groups[k].append(r)
        scores.update(combine(audit, parts))
        published = load(OUT/"scores"/f"{name}.csv", MODELS, rows)
        for model, t in THRESHOLDS.items():
            pairs = [(float(rec[model]), scores[clip, seed, "clean" if seed == -1
                      else "tx10", "wide16", level, end][model])
                     for (clip, seed, level, end), rec in published.items()]
            old, new = np.asarray(pairs).T
            parity.append(dict(speaker=name, model=model, trials=len(old),
                               max_abs_diff=float(np.max(np.abs(old-new))),
                               decision_changes=int(np.count_nonzero((old >= t) != (new >= t)))))
    target = folder/"summary"
    target.mkdir(exist_ok=True, parents=True)
    write_csv(target/"signal_qc.csv", list(summarize_qc(groups)))
    write_csv(target/"baseline_check.csv", parity)
    if any(r["decision_changes"] for r in parity):
        print("WARNING: wide16 decisions differ from published scores. Review baseline_check.csv.")
    summarize(speakers, scores, target)
    print(f"{len(scores)} paired inputs. Exploratory EMIME results in {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"runs/emime_channels")
    tasks = parser.add_subparsers(dest="action", required=True)
    audit = tasks.add_parser("audit", help="Reconstruct and hash inputs without inference")
    audit.add_argument("--speaker", help="One manifest speaker (default all)")
    score = tasks.add_parser("score", help="Explicitly run one frozen model on one speaker")
    score.add_argument("model", choices=MODELS)
    score.add_argument("speaker")
    for task in (audit, score):
        task.add_argument("--cache-only", action="store_true", help="Forbid media downloads")
    score.add_argument("--threads", type=int, default=3)
    score.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    score.add_argument("--checkpoint", type=Path, default=Path("../model.safetensors"))
    tasks.add_parser("summarize", help="Offline, requires all audit and score partitions")
    args = parser.parse_args()
    speakers, hashes = locked()
    if args.action == "summarize":
        return analyze(args.out, speakers)
    if args.speaker is not None and args.speaker not in speakers:
        parser.error("Unknown speaker")
    if args.action == "score" and args.threads < 1:
        parser.error("Expected a positive thread count")
    produce(args, speakers, hashes)


if __name__ == "__main__":
    main()
