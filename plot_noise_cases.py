"""Plot matched 10 dB decisions for the four pilot cases from the exported CSVs."""
import argparse
import csv
from html import escape
import json
from pathlib import Path


def render(folder):
    meta = json.loads((folder / "run.json").read_text())
    cuts, seeds = meta["thresholds"], meta["noise_seeds"]
    with (Path(__file__).parent / "pilot/cases.csv").open() as f:
        cases = [r["id"] for r in csv.DictReader(f)]
    scores = {}
    for c in ("snr10", "band8_snr10"):
        with (folder / f"scores_{c}.csv").open() as f:
            for r in csv.DictReader(f):
                a = float(r["aasist"]) >= cuts["aasist"]
                b = float(r["mms"]) >= cuts["mms"]
                scores[r["id"], c, int(r["seed"])] = int(a) + 2 * int(b)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 480" width="1100" height="480">',
           '<title>Detector errors at 10 dB SNR on the four original MMS misses</title>',
           '<rect width="1100" height="480" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#17283d">']
    colors = ["#dfe7ec", "#1976a6", "#d97518", "#682c71"]
    labels = ["Neither missed", "Only AASIST missed", "Only MMS missed", "Both missed"]

    def text(x, y, message, size=15, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(message))}</text>')

    def square(x, y, index):
        svg.append(f'<rect x="{x}" y="{y}" width="18" height="20" rx="3" fill="{colors[index]}"/>')

    text(24, 37, "Which detector missed each fake at 10 dB SNR?", 25, True)
    for i, left in enumerate((24, 230, 470, 700)):
        square(left, 56, i)
        text(left + 26, 72, labels[i], 16)
    text(24, 114, "Recording", 14, True)
    text(150, 114, "kHz", 14, True)
    text(209, 101, "Noise seed", 13, True)
    for j in (0, 5, 10, 15, 20, 25, 29):
        text(218 + 20*j, 122, seeds[j], 13, anchor="middle")
    for j, label in enumerate(("AASIST", "MMS", "Both")):
        text(865 + 85*j, 114, label, 14, True, "middle")
    for i, uid in enumerate(cases):
        top = 137 + 73*i
        svg.append(f'<path d="M24 {top-8}H1076" stroke="#cbd5df"/>')
        text(24, top + 29, uid, 16, True)
        for r, condition in enumerate(("snr10", "band8_snr10")):
            y = top + r*26
            text(164, y+16, (16, 8)[r], 15, anchor="middle")
            outcomes = [scores[uid, condition, s] for s in seeds]
            for j, value in enumerate(outcomes):
                square(209 + 20*j, y, value)
            for j, n in enumerate((sum(v & 1 for v in outcomes),
                                   sum(v >= 2 for v in outcomes), outcomes.count(3))):
                text(865 + 85*j, y+16, n, 16, j == 2, "middle")
    text(24, 444, "Each column pairs the same noise draw across models and bandwidths for one recording.", 15)
    text(24, 466, "8 kHz denotes the resampling round trip. Counts on the right are misses out of 30 draws.", 15)
    (folder / "cases.svg").write_text("\n".join(svg + ["</g>", "</svg>"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing run.json and the score CSVs")
    render(parser.parse_args().folder)
