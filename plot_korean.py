"""Regenerate both report figures from aggregate tables only."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from emime_probes import ROOT, read_csv

INK, MUTED, RULE, LIGHT = "#132942", "#435973", "#d0dce7", "#f2f6f9"
TEAL, BLUE, RUST = "#087568", "#275dab", "#ac4828"
MODELS = (("aasist", "AASIST"), ("mms", "MMS-300M"))
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def panel(height):
    fig = plt.figure(figsize=(12, height/100), dpi=160, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1200), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, value, size=11, color=INK, bold=False, align="left"):
    ax.text(x, y, value, va="center", ha=align, color=color,
            weight="bold" if bold else "normal", fontsize=size)


def rule(ax, x, y, width, color=RULE, lw=1):
    ax.plot((x, x+width), (y, y), color=color, lw=lw, solid_capstyle="butt")


def bar(ax, x, y, pct, color, width=194):
    ax.add_patch(Rectangle((x, y-5), width, 10, fc="#e2ebf1", ec="none"))
    ax.add_patch(Rectangle((x, y-5), width*pct/100, 10, fc=color, ec="none"))
    label(ax, x+width+66, y, f"{pct:.1f}", size=11.5, bold=True, align="right")


def primary(folder):
    data = {(r["model"], r["view"]): r for r in read_csv(folder/"overall.csv")}
    views = [("wide16", "16 kHz"), ("pcm8", "8 kHz PCM"), ("mulaw", "G.711 μ-law"),
             ("alaw", "G.711 A-law"), ("level16", "16 kHz · fixed RMS"),
             ("level_mu", "μ-law · fixed RMS")]
    fig, ax = panel(850)
    label(ax, 30, 32, "01    /    KOREAN SPEECH     ·     MATCHED PROMPTS", 11, TEAL, True)
    label(ax, 30, 76, "Do fewer misses come with fewer false alarms?", 21, bold=True)
    label(ax, 30, 114, "Each row uses the same two-second windows. All bars run from 0 to 100%.", 13, MUTED)
    metrics = ((315, "False alarms ↓", "457 genuine", "fpr", RUST),
               (620, "Misses ↓", "2,538 synthetic", "miss", BLUE),
               (920, "Matched rank ↑", "2,742 comparisons", "rank", TEAL))
    for x, title, count, _, color in metrics:
        label(ax, x, 161, title, 13.5, color, True)
        label(ax, x, 185, count, 11, MUTED)
    for i, (model, title) in enumerate(MODELS):
        y = 211 + i*277
        rule(ax, 30, y, 1140, INK, 1.25)
        label(ax, 30, y+22, title, 14, bold=True)
        for j, (view, name) in enumerate(views):
            yy = y+56 + 36*j + (8 if j >= 4 else 0)
            if j >= 4:
                ax.add_patch(Rectangle((30, yy-18), 1140, 36, fc=LIGHT, ec="none"))
            label(ax, 45, yy, name, 12)
            for x, _, _, metric, color in metrics:
                bar(ax, x, yy, float(data[model, view][metric]), color, 182)
    rule(ax, 30, 764, 1140)
    label(ax, 30, 789, "Matched rank is the share of same-prompt comparisons in which the genuine score is higher. Ties count half.", 11, MUTED)
    label(ax, 30, 817, "Shaded rows use a common input RMS target of −27.62 dBFS before transmission, with peak protection.", 11, MUTED)
    fig.savefig(folder/"matched.png")
    plt.close(fig)


def secondary(folder):
    detail = read_csv(folder/"systems.csv")
    data = {(r["model"], r["view"], r["system"]): int(r["misses"]) for r in detail}
    overall = {(r["model"], r["view"]): int(r["false_alarms"])
               for r in read_csv(folder/"speechfake.csv")}
    fig, ax = panel(622)
    label(ax, 30, 32, "02    /    SPEECHFAKE     ·     KOREAN TEST SUBSET", 11, TEAL, True)
    label(ax, 30, 78, "Which systems get through at the frozen thresholds?", 20.5, bold=True)
    label(ax, 30, 117, "Each dot is one missed synthetic clip out of 20. The same clips are tested on both channels.", 13, MUTED)
    systems = (("CosyVoice", "TTS"), ("EdgeTTS", "TTS"), ("MeloTTS", "TTS"),
               ("OpenVoice", "VC"), ("SeedVC", "VC"))
    channels = (("wide16", "16 kHz", BLUE), ("mulaw", "G.711 μ-law", TEAL))
    for j, (name, kind) in enumerate(systems):
        y = 244 + j*53
        label(ax, 30, y, name, 12.5, bold=True)
        label(ax, 178, y, kind, 11, MUTED)
        rule(ax, 30, y+26, 1140)
    for i, (model, name) in enumerate(MODELS):
        x = 250+476*i
        label(ax, x, 164, name, 14.5, bold=True)
        rule(ax, x, 184, 435, INK, 1.15)
        for c, (view, title, color) in enumerate(channels):
            xx = x+225*c
            label(ax, xx, 204, title, 11.5, color, True)
            for j, (system, _) in enumerate(systems):
                y = 244+j*53
                count = data[model, view, system]
                for k in range(20):
                    ax.scatter(xx+5+15*(k % 10), y-7+14*(k//10), s=42, linewidths=0,
                               color=color if k < count else "#e2e9f0")
                label(ax, xx+190, y, str(count), 13, bold=True, align="right")
            label(ax, xx, 520, f"{overall[model, view]} / 100", 13, color, True)
    label(ax, 30, 520, "False alarms", 12.5, bold=True)
    rule(ax, 30, 548, 1140, INK)
    label(ax, 30, 573, "The last row counts genuine Common Voice recordings flagged as synthetic. TTS = text to speech. VC = voice conversion.", 10.6, MUTED)
    label(ax, 30, 598, "Each system has only 20 examples. One missed clip changes its measured miss rate by five percentage points.", 10.6, MUTED)
    fig.savefig(folder/"systems.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT/"korean")
    args = parser.parse_args()
    primary(args.folder)
    secondary(args.folder)
