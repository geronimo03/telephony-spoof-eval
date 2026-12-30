"""Score the fixed pilot test clips with 30 new paired Gaussian noise realizations."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
PILOT = json.loads((ROOT / "pilot/run.json").read_text())
SEEDS = tuple(range(30))
CONDITIONS = ("band8_snr20", "band8_snr10", "snr20", "snr10")
MODELS = ("aasist", "mms")
THRESHOLDS = {"aasist": PILOT["clean_dev_threshold"], "mms": 0.9366294275969267}


def protocol(repo):
    folder = repo.resolve()
    reference = folder / "experiments/telephony/pilot"
    source = json.loads((reference / "run.json").read_text())
    for key in ("seed", "limit", "max_seconds", "protocol_sha256", "conditions"):
        if source[key] != PILOT[key]:
            raise ValueError(f"Pilot mismatch for {key}")
    if json.loads((reference / "thresholds.json").read_text())["frozen"] != THRESHOLDS["mms"]:
        raise ValueError("Unexpected MMS threshold")
    sys.path.insert(0, str(folder))
    from experiments.telephony import generate_protocols as data
    if list(data.CONDITIONS) != PILOT["conditions"] or tuple(data.CONDITIONS[4:]) != CONDITIONS:
        raise ValueError("Channel order changed")
    return data


def test_rows(rows):
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != PILOT["protocol_sha256"]:
        raise ValueError("The split or recording identities changed")
    return [r for r in rows if r["Proportion"] == "test"]


def make_batch(data, get, row):
    # Original eight views are controls only. The split seed never changes.
    control = data.make_views(get(row), row, PILOT["seed"], PILOT["max_seconds"])
    fresh = [data.make_views(get(row), row, s, PILOT["max_seconds"])[4:] for s in SEEDS]
    return np.concatenate([control, *fresh]).astype("<f4", copy=False)


def setup_model(args):
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(PILOT["seed"])
    if args.model == "aasist":
        from aasist_adapter import AASISTScorer
        scorer = AASISTScorer()
        scorer.model.encoder.to(memory_format=torch.channels_last)
        return lambda x: np.concatenate([scorer.score(x[i:i+args.batch_size])
                                         for i in range(0, len(x), args.batch_size)])
    from experiments.telephony.extract import encode, load_model
    model, _ = load_model(args.checkpoint, "cpu")

    def mms_score(x):
        logits, _ = encode(model, x, "cpu", args.batch_size)
        z = logits.astype(np.float64)
        return z[:, 1] - z[:, 0]

    return mms_score


def run(args):
    # The two repositories each have a models directory. Import the local
    # AASIST first, and run the detectors in separate Python processes.
    if args.model == "aasist":
        import aasist_adapter
    data = protocol(args.pilot_repo)
    score = setup_model(args)
    folder = args.out / args.model
    folder.mkdir(exist_ok=True, parents=True)
    selection = SimpleNamespace(itw=args.itw, seed=PILOT["seed"], limit=PILOT["limit"])
    reference = hashlib.sha256()
    start = time.monotonic()
    with data.dataset(selection) as (rows, get):
        for i, row in enumerate(test_rows(rows)):
            if not args.start <= i < args.stop:
                continue
            x = make_batch(data, get, row)
            reference.update(x[:8].tobytes())
            digest = hashlib.sha256(x.tobytes()).hexdigest()
            target = folder / (row["ID"] + ".npz")
            if target.exists():
                with np.load(target, allow_pickle=False) as saved:
                    if saved["digest"].item() != digest or saved["model"].item() != args.model:
                        raise ValueError(f"Stale cache entry in {target}")
                continue
            values = score(x)
            if values.shape != (8 + 4 * len(SEEDS),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid outputs for {row['ID']}")
            tmp = target.with_suffix(".tmp.npz")
            np.savez(tmp, digest=digest, model=args.model, scores=values,
                     threads=args.threads, batch_size=args.batch_size)
            tmp.replace(target)
            print(f"{args.model} {i+1}/72, {time.monotonic()-start:.1f}s elapsed", flush=True)
    if args.start == 0 and args.stop == 72 and reference.hexdigest() != PILOT["test_views_sha256"]:
        raise ValueError("Pilot control audio mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--checkpoint", type=Path, default=Path("telephony-assets/model.safetensors"))
    p.add_argument("--out", type=Path, default=Path("runs/noise30"))
    p.add_argument("--start", type=int, default=0, help="First test row, zero based")
    p.add_argument("--stop", type=int, default=72, help="Exclusive end of test rows")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch-size", type=int)
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = 1 if args.model == "aasist" else 8
    if not 0 <= args.start < args.stop <= 72 or min(args.threads, args.batch_size) < 1:
        p.error("Invalid row range, batch size or thread count")
    run(args)
