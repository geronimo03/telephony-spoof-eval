"""Reproduce the AntiDeepfake In-the-Wild pilot with the bundled AASIST model."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
import soundfile
import torch

from aasist_adapter import AASISTScorer, CHECKPOINT_SHA256

PILOT_COMMIT = "78d6c85c860b9d11892ac99360db53f4662a6e1c"
PROTOCOL_SHA256 = "b44c7bb3b7089fd7a3673ff21850904060351c2e15d4499bd2c82668eefedddb"
PILOT_FILES = {
    "generate_protocols.py": "5ab99828ad37a159a41beaaea34e741f0497138a18e0fb80e44c6e331d609e4d",
    "channel_simulator.py": "96e54ad2b9fa97fc90fd60f48797fdde673d32649136f44483e0a394c25b1afb",
    "evaluate_robustness.py": "a49e76e574b224dafa427d1325abb2686df0b257cf824c962ad5d01da1881bb2",
}
SEED, LIMIT, MAX_SECONDS, BOOTSTRAP = 1234, 128, 2.0, 2000


def load_protocol(root):
    """Use the original split, simulator and metric code without maintaining a fork."""
    folder = root.resolve() / "experiments" / "telephony"
    for name, expected in PILOT_FILES.items():
        source = folder / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected {source} from AntiDeepfake at {PILOT_COMMIT}")
    sys.path.insert(0, str(folder.parent))
    from telephony import evaluate_robustness, generate_protocols
    return generate_protocols, evaluate_robustness


def check_protocol(rows):
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != PROTOCOL_SHA256:
        raise ValueError("Trial order, labels, speakers, splits or ZIP entries differ from the pilot")


def score_split(protocol, scorer, rows, get_source, split, folder):
    trials = [r for r in rows if r["Proportion"] == split]
    conditions = ("clean",) if split == "valid" else protocol.CONDITIONS
    digest = hashlib.sha256()
    with ExitStack() as stack:
        writers = []
        for condition in conditions:
            path = folder / f"{split}_{condition}.csv"
            f = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["ID", "Label", "BonaFideLogit", "Score"])
            writers.append(writer)

        for i, row in enumerate(trials, 1):
            views = protocol.make_views(get_source(row), row, SEED, MAX_SECONDS)
            # The original valid views start with clean. Only that view fits the cut.
            views = views[:len(conditions)]
            digest.update(views.astype("<f4", copy=False).tobytes())
            scores = scorer.score(views)
            for writer, score in zip(writers, scores, strict=True):
                # The shared evaluator subtracts Score[0] from Score[1].
                # This pair encodes a scalar, not the model's two output logits.
                z = float(score)
                writer.writerow([row["ID"], int(row["Label"] == "real"), z, json.dumps([0.0, z])])
            if i % 10 == 0 or i == len(trials):
                print(f"{split} {i}/{len(trials)}", flush=True)
    return digest.hexdigest()


def run(pilot_repo, itw, out):
    protocol, metrics = load_protocol(pilot_repo)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    args = SimpleNamespace(itw=itw, limit=LIMIT, seed=SEED)
    manifests, scores = out / "manifests", out / "scores"
    with protocol.dataset(args) as (rows, get_source):
        check_protocol(rows)
        out.mkdir(parents=True, exist_ok=False)
        scores.mkdir()
        protocol.write_manifests(rows, manifests)
        scorer = AASISTScorer()
        valid_hash = score_split(protocol, scorer, rows, get_source, "valid", scores)
        cut = metrics.fit_threshold(manifests, scores)
        print(f"Frozen clean development threshold = {cut}", flush=True)
        (out / "threshold.json").write_text(json.dumps({"valid_clean": cut}) + "\n")
        test_hash = score_split(protocol, scorer, rows, get_source, "test", scores)

    metrics.evaluate(manifests, scores, out / "results", protocol.CONDITIONS,
                     bootstrap=BOOTSTRAP, seed=SEED, threshold=cut)
    metadata = dict(
        pilot_commit=PILOT_COMMIT, protocol_sha256=PROTOCOL_SHA256,
        checkpoint_sha256=CHECKPOINT_SHA256, model="AASIST", samples=scorer.samples,
        score="raw bona fide logit", clean_dev_threshold=cut,
        valid_clean_sha256=valid_hash, test_views_sha256=test_hash,
        conditions=protocol.CONDITIONS, dataset="In-the-Wild", limit=LIMIT,
        seed=SEED, max_seconds=MAX_SECONDS, bootstrap=BOOTSTRAP,
        device="cpu", threads=torch.get_num_threads(), python=platform.python_version(),
        versions={m.__name__: m.__version__ for m in (torch, np, scipy, soundfile)},
    )
    (out / "run.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    print((out / "results" / "metrics.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    parser.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    parser.add_argument("--out", type=Path, default=Path("runs/aasist"), help="New directory")
    args = parser.parse_args()
    run(args.pilot_repo, args.itw, args.out)
