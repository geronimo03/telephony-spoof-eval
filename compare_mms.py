"""Match AASIST errors to the frozen MMS-300M scores in the original pilot."""
import argparse
import ast
import csv
import io
import json
import math
from pathlib import Path

# MMS published per-fake scores for these six views, aggregate rates for all eight.
MATCHED = ("clean", "band8", "snr20", "snr10", "band8_snr20", "band8_snr10")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_mms(folder):
    """Read only the literal CSV in the tagged cell. Never run notebook code."""
    notebook = json.loads((folder / "Missed-deepfakes-lab.ipynb").read_text())
    cell, = [c for c in notebook["cells"] if "pilot-data" in c["metadata"].get("tags", [])]
    statements = ast.parse("".join(cell["source"])).body
    data, = [ast.literal_eval(s.value) for s in statements if isinstance(s, ast.Assign)
             and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "data"]
    rows = list(csv.DictReader(io.StringIO(data)))
    if len(rows) != 27 or len({r["id"] for r in rows}) != 27:
        raise ValueError("Expected 27 distinct fake IDs in the pilot notebook")
    cut = json.loads((folder / "pilot/thresholds.json").read_text())["frozen"]
    missed = {c: {r["id"] for r in rows if float(r[c]) >= cut} for c in MATCHED}
    if len(missed["snr10"]) != 4 or missed["snr10"] != missed["band8_snr10"]:
        raise ValueError("Expected the original four shared MMS misses at 10 dB")
    return {r["id"] for r in rows}, missed


def read_score(row):
    z = float(row["BonaFideLogit"])
    left, right = json.loads(row["Score"])
    if not math.isfinite(z) or right - left != z:
        raise ValueError(f"Invalid or inconsistent AASIST score for {row['ID']}")
    return z


def compare(run, pilot_repo):
    folder = pilot_repo / "experiments/telephony"
    config = json.loads((run / "run.json").read_text())
    original = json.loads((folder / "pilot/run.json").read_text())
    for key in ("protocol_sha256", "seed", "max_seconds", "conditions"):
        if config[key] != original[key]:
            raise ValueError(f"Mismatched pilot setting for {key}")
    ids, mms = read_mms(folder)
    cut = config["clean_dev_threshold"]
    if not math.isfinite(cut) or cut != json.loads((run / "threshold.json").read_text())["valid_clean"]:
        raise ValueError("Expected the frozen AASIST threshold")
    aasist = {}
    for c in MATCHED:
        scores = read(run / "scores" / f"test_{c}.csv")
        fakes = [r for r in scores if r["Label"] == "0"]
        if len(fakes) != len(ids) or {r["ID"] for r in fakes} != ids:
            raise ValueError(f"Fake ID mismatch in {c}")
        aasist[c] = {r["ID"] for r in fakes if read_score(r) >= cut}

    results = run / "results"
    caught_clean = ids - mms["clean"] - aasist["clean"]
    with (results / "overlap.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["condition", "n_fake", "miss_mms", "miss_aasist", "miss_both",
                         "caught_by_both_clean", "new_mms", "new_aasist", "new_both"])
        for c in MATCHED:
            m, a = mms[c], aasist[c]
            writer.writerow([c, len(ids), len(m), len(a), len(m & a), len(caught_clean),
                             len(m & caught_clean), len(a & caught_clean), len(m & a & caught_clean)])

    cases = mms["snr10"] & mms["band8_snr10"]
    with (results / "cases.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", *["aasist_" + c for c in MATCHED]])
        for uid in sorted(cases, key=lambda s: int(s.split("-")[-1])):
            writer.writerow([uid, *["miss" if uid in aasist[c] else "caught" for c in MATCHED]])
    for name in ("overlap.csv", "cases.csv"):
        print((results / name).read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    parser.add_argument("--run", type=Path, default=Path("runs/aasist"))
    args = parser.parse_args()
    compare(args.run, args.pilot_repo)
