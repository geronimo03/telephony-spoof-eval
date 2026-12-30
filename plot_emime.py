"""Draw speaker-weighted changes and paired 95% speaker bootstrap intervals."""
import math

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from emime_probes import OUT, SYSTEMS, read_csv
from emime_summary import PRIMARY

INK, SUB, REAL, FAKE = "#142A40", "#486076", "#AC4B16", "#026B78"
LABELS = ["Genuine", "All clones", *SYSTEMS[1:]]
GROUPS = ["genuine", "clones", *SYSTEMS[1:]]
TITLES = ["A   Double the mixture", "B   Continue speech and noise", "C   Fade to noise"]


def draw():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "text.color": INK, "svg.hashsalt": "emime28266"})
    table = {(r["model"], r["group"], r["contrast"]): r for r in read_csv(OUT/"comparisons.csv")
             if r["noise"] == "10dB" and r["contrast"] in PRIMARY}
    fig = plt.figure(figsize=(12.2, 9.3), facecolor="white")
    fig.text(.04, .944, "How did gain and duration affect error rates?", fontsize=21, weight="bold")
    fig.text(.04, .903, "Change from the quiet 2 s prefix at 10 dB SNR, in percentage points", fontsize=13, color=SUB)
    fig.text(.04, .862, "False alarms on genuine speech", color=REAL, fontsize=11, weight="bold")
    fig.text(.362, .862, "Misses on cloned speech", color=FAKE, fontsize=11, weight="bold")
    for i, (model, name) in enumerate([("aasist", "AASIST"), ("mms", "MMS-300M")]):
        bound = max(abs(float(r[k])) for (m, g, c), r in table.items() if m == model
                    for k in ("low_pp", "high_pp"))
        limit = max(1, math.ceil(bound/2)*2 if bound < 15 else math.ceil(bound/10)*10)
        left = .20 + .411*i
        fig.text(left, .805, name, fontsize=15, weight="bold")
        for j, contrast in enumerate(PRIMARY):
            bottom = .591-.224*j
            ax = fig.add_axes([left, bottom, .305, .171])
            ax.set(xlim=(-limit*1.02, limit*1.02), ylim=(5.55, -.55))
            ax.axis("off")
            if i == 0:
                fig.text(.04, bottom+.183, TITLES[j], fontsize=11.5, weight="bold")
            for tick in np.linspace(-limit, limit, 5):
                ax.axvline(tick, color="#768A9B" if tick == 0 else "#E1E9EF", lw=1)
                if j == 2:
                    ax.text(tick, 5.95, f"{tick:+g}" if tick else "0",
                            ha="center", va="top", fontsize=10, color=SUB)
            for k, (label, group) in enumerate(zip(LABELS, GROUPS)):
                color = REAL if group == "genuine" else FAKE
                strong = k < 2
                r = table[model, group, contrast]
                x, lo, hi = (float(r[key]) for key in ("delta_pp", "low_pp", "high_pp"))
                if i == 0:
                    ax.text(-.043, k, label, va="center", ha="right", fontsize=10.8,
                            weight="bold" if strong else "normal", color=color if strong else SUB,
                            transform=ax.get_yaxis_transform())
                ax.plot([lo, hi], [k, k], lw=2, color=color, solid_capstyle="round")
                ax.plot(x, k, "o" if k else "s", ms=7 if strong else 5,
                        color=color, markeredgecolor="white", markeredgewidth=.6)
                value = f"{x:+.1f}" if abs(x) >= .05 else "0.0"
                ax.text(1.19, k, value, va="center", ha="right", fontsize=10.5,
                        color=color, weight="bold" if strong else "normal",
                        transform=ax.get_yaxis_transform())
    fig.text(.04, .065, "Left of zero means fewer errors. Lines show 95% intervals from 10,000 speaker resamples.",
             fontsize=11, color=SUB)
    fig.text(.04, .03, "Each of the 13 speakers has equal weight. The horizontal scale is set separately for each detector.",
             fontsize=11, color=SUB)
    path = OUT/"changes.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


if __name__ == "__main__":
    draw()
