"""Rebuild the ItW-28266 figures from source audio and the exported tables."""
import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from case_probes import LENGTH, SR, TARGET, sources, power
from case_summary import db, read


INK, RED, BLUE, GRID = "#142d44", "#b3452d", "#006f7c", "#dce5eb"
mpl.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "none",
                     "svg.hashsalt": "itw28266", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0})


def save(fig, path):
    fig.savefig(path, metadata={"Date": None}, facecolor="white")
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def envelope(wave, out):
    fig, ax = plt.subplots(figsize=(10.6, 3.55))
    fig.subplots_adjust(left=.09, right=.97, bottom=.23, top=.72)
    frames = np.lib.stride_tricks.sliding_window_view(wave, 320)[::160]
    y = db(np.mean(frames**2, axis=1))
    t = np.arange(len(y)) / 100 + .01
    ax.axvspan(0, .36, color="#ffefdf")
    ax.axvspan(2, len(wave)/SR, color="#dff1ed")
    ax.plot(t, y, color=INK, lw=1.5)
    ax.axhline(db(power(wave[:LENGTH])) - 10, color=RED, lw=1.5, ls="--")
    ax.set(xlim=(0, len(wave) / SR), ylim=(-90, -10), xlabel="Time in recording (seconds)",
           ylabel="Frame RMS (dBFS)", xticks=[0, .36, 1, 1.5, 2, 2.5, 2.961],
           xticklabels=["0", "0.36", "1", "1.5", "2", "2.5", "2.961"])
    ax.text(.18, -18, "Quiet start", ha="center", fontsize=10)
    ax.text(2.48, -18, "Outside the pilot excerpt", ha="center", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=.7)
    fig.text(.03, .89, "ItW-28266   /   What the two-second excerpt leaves out",
             fontsize=16, fontweight="bold")
    fig.text(.03, .79, "20 ms frames, 10 ms hop. The dashed line marks the RMS of the added 10 dB noise.",
             fontsize=11)
    save(fig, out / "envelope.svg")


def outcomes(out):
    primary = {r["condition"]: r for r in read(out / "conditions.csv")
               if r["id"] == TARGET and r["seeds"] == "all"}
    context = {r["condition"]: r for r in read(out / "context.csv")}
    selections = [
        (primary, "white10", "Original two seconds"),
        (primary, "double10", "Same mixture, twice the amplitude"),
        (primary, "white15", "Less noise, 15 dB SNR"),
        (primary, "white20", "Less noise, 20 dB SNR"),
        (context, "prefix10", "Original two seconds"),
        (context, "noise_tail", "Extend with noise after a short fade"),
        (context, "full_fixed", "Extend with the actual continuation")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.95))
    fig.subplots_adjust(left=.355, right=.97, top=.72, bottom=.08, wspace=.12)
    fig.text(.023, .912, "Misses out of 60 paired draws", weight="bold", size=17)
    fig.text(.023, .84, "The first block changes level or noise strength. The second holds the noisy prefix fixed.")
    for i, (model, color, label) in enumerate([("aasist", BLUE, "AASIST"), ("mms", RED, "MMS-300M")]):
        ax = axes[i]
        ax.set(xlim=(0, 70), ylim=(-.6, 8.4), yticks=[], xticks=[])
        ax.set_title(label, fontsize=13, color=color, fontweight="bold", loc="left")
        for j, (data, key, description) in enumerate(selections):
            pos = [7, 6, 5, 4, 2, 1, 0][j]
            value = int(data[key][model + "_miss"])
            ax.barh(pos, 60, height=.56, color="#e7eef2")
            ax.barh(pos, value, height=.56, color=color)
            ax.text(64, pos, str(value), va="center", ha="center", weight="bold")
            if i == 0:
                ax.text(-3, pos, description, va="center", ha="right")
        if i == 0:
            for pos, header in [(8, "SEEDS 0–59   /   10 dB REFERENCE"),
                                (3, "SEEDS 60–119   /   10 dB PREFIX")]:
                ax.text(-3, pos, header, ha="right", va="center", size=10, weight="bold")
    save(fig, out / "decisions.svg")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-repo", type=Path, default=Path("../AntiDeepfake"))
    p.add_argument("--itw", type=Path, default=Path("telephony-assets/index-128.zip"))
    p.add_argument("--out", type=Path, default=Path("case28266"))
    args = p.parse_args()
    audio, _ = sources(args.pilot_repo, args.itw)
    envelope(audio[TARGET], args.out)
    outcomes(args.out)
