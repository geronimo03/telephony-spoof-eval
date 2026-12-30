"""Render the case figure from published CSVs without a model or audio."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from and_influence import ROOT, TARGET, read


def draw(src, out):
    ink, blue, orange, green = "#142E42", "#1B589F", "#BB4A20", "#007668"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9DAFBE", "axes.labelcolor": ink,
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.titlecolor": ink, "axes.titleweight": "bold",
                         "svg.fonttype": "none", "svg.hashsalt": "10602"})
    fig = plt.figure(figsize=(12, 7.1))
    grid = fig.add_gridspec(2, 2, height_ratios=(.74, 1.06), left=.08, right=.97,
                            top=.93, bottom=.11, wspace=.24, hspace=.60)
    env, scores, gap = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for ax in (env, scores, gap):
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", lw=.7, color="#DDE5EC")
        ax.set_axisbelow(True)

    ref = next(r for r in read(src / "genuine.csv") if r["id"] == TARGET)
    frames = read(src / "envelope.csv")
    t = np.array([int(r["start_ms"]) for r in frames]) / 1000
    levels = np.array([float(r["rms_dbfs"]) for r in frames])
    env.set_title("A    Energy concentrates at the end of the two-second excerpt", loc="left", pad=11)
    env.axvspan(0, .9, color="#E5F1FB", zorder=-1)
    env.axvspan(1.9, 2, color="#FBE4D9", zorder=-1)
    env.stairs(levels, np.r_[t, 2], color=ink, lw=1.8, baseline=None)
    env.set(xlim=(0, 2), ylim=(-65, -15), yticks=[-60, -50, -40, -30, -20],
            ylabel="Frame RMS (dBFS)", xlabel="Time (s)", xticks=np.arange(0, 2.1, .2))
    env.text(.03, -23, f"First 900 ms   ·   {float(ref['first_900ms_pct']):.1f}% of energy",
             color=blue, weight="bold")
    env.annotate(f"Final 100 ms   ·   {float(ref['last_100ms_pct']):.1f}% of energy",
                 xy=(1.95, -20), xytext=(1.80, -20), ha="right", va="center",
                 color=orange, weight="bold", arrowprops=dict(arrowstyle="->", color=orange))

    pts = read(src / "operating_points.csv")
    fit = next(r for r in pts if r["sample"] == "full" and r["policy"] == "fit_proportional")
    mx, ay = float(fit["and_mms_lt"]), float(fit["and_aasist_lt"])
    data = {(r["condition"], int(r["seed"])): (float(r["mms"]), float(r["aasist"]))
            for r in read(src / "probes.csv")}
    scores.set_title("B    Same draws, twice the amplitude", loc="left", pad=12)
    scores.set(xlim=(-.6, 4.55), ylim=(-3, 1.1), xlabel="MMS score", ylabel="AASIST score")
    scores.add_patch(Rectangle((-.6, -3), mx+.6, ay+3, fc="#FBEAE2", zorder=-2))
    for v, fn in [(mx, scores.axvline), (ay, scores.axhline)]:
        fn(v, color="#61788A", lw=1.2, ls="--")
    for seed in range(30):
        p, q = data["original", seed], data["double", seed]
        scores.plot(*zip(p, q), lw=.85, color="#B5C6D1", zorder=1)
    for name, color, shape in [("original", blue, "o"), ("double", orange, "^")]:
        points = np.array([data[name, i] for i in range(30)])
        scores.scatter(*points.T, marker=shape, c=color, s=34, edgecolors="white",
                       linewidths=.65, zorder=3)
    scores.text(-.45, .76, "Original", color=blue, weight="bold")
    scores.text(3.1, -2.73, "2× gain", color=orange, weight="bold")
    scores.text(-.45, -2.73, "AND flags fake", color=ink, size=10)

    gap.set_title("C    Extra fake trials detected after refitting", loc="left", pad=12)
    rows = read(src / "cap_sensitivity.csv")
    for group, color, label, shape in [("full", blue, "All recordings", "o"),
                                      ("without_target", green, "Without ItW-10602", "s")]:
        pairs = [(int(r["cap"]), int(r["delta_tp"])) for r in rows if r["sample"] == group]
        gap.plot(*zip(*pairs), marker=shape, ms=4, lw=2, color=color, label=label)
        cap = 64 if group == "full" else 62
        value = dict(pairs)[cap]
        gap.scatter(cap, value, s=80, color=color, ec="white", zorder=3)
        gap.annotate(f"{value:+d}" if value else "0", xy=(cap, value),
                     xytext=(0, 10), textcoords="offset points", ha="center", color=color,
                     weight="bold")
    gap.set(xlim=(54.65, 70.35), ylim=(-4, 76), xticks=[55, 58, 60, 62, 64, 66, 68, 70],
            xlabel="Allowed false positives (count)", ylabel="AND minus MMS (out of 810)")
    gap.legend(loc="upper right", frameon=False, fontsize=10)
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, metadata={"Date": None} if out.suffix == ".svg" else {})
    plt.close(fig)
    if out.suffix == ".svg":
        lines = out.read_text(encoding="utf-8").splitlines()
        out.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "case10602")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/case10602/influence.svg")
    args = parser.parse_args()
    draw(args.src, args.out)
