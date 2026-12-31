"""Regenerate the report figures from aggregate tables only."""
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
    label(ax, 30, 32, "03    /    SPEECHFAKE     ·     KOREAN TEST SUBSET", 11, TEAL, True)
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



def variation(folder):
    """Two descriptive slices at native level. Both use a common 0–100% scale."""
    fig, ax = panel(675)
    label(ax, 30, 32, "02    /    KOREAN SPEECH     ·     ERROR CONCENTRATION", 11, TEAL, True)
    label(ax, 30, 74, "How do errors vary by speaker and synthetic voice?", 20.5, bold=True)
    for j, (view, color) in enumerate([("16 kHz", BLUE), ("G.711 μ-law", TEAL)]):
        x = 38 + 148*j
        ax.scatter(x, 115, s=98, marker="o" if j == 0 else "D", c=color)
        label(ax, x+18, 115, view, 12, color, True)
    label(ax, 1170, 115, "Right-hand columns count errors on each path.", 11.5, MUTED, align="right")

    def draw(x, title, file, model, unit, metric, count, n):
        rows = [r for r in read_csv(folder/file) if r['model'] == model]
        d = {(r[unit], r['view']): r for r in rows}
        names = sorted({r[unit] for r in rows}, key=lambda key: (-float(d[key, 'wide16'][metric]), key))
        label(ax, x, 169, title, 13.1, bold=True)
        rule(ax, x, 191, 540, INK)
        label(ax, x, 214, "Speaker" if unit == "speaker" else "Voice", 11.2, MUTED, True)
        for t in [0, 50, 100]:
            col = x+132+t*2.22
            label(ax, col, 214, f"{t}%", 10, MUTED, align="center")
            ax.plot([col, col], [231, 221+36*len(names)+20], lw=1, color=RULE, zorder=0)
        for j, (v, c) in enumerate([("16 kHz", BLUE), ("μ-law", TEAL)]):
            label(ax, x+449+85*j, 214, v, 10.8, c, True, "right")
        for i, name in enumerate(names):
            y = 250+36*i
            label(ax, x, y, name.removesuffix("Neural"), 11.5)
            coords = []
            for j, (v, c, marker) in enumerate([("wide16", BLUE, "o"), ("mulaw", TEAL, "D")]):
                r = d[name, v]
                pos = (x+132+float(r[metric])*2.22, y-5.5+11*j)
                coords.append(pos)
                ax.scatter(*pos, s=53, color=c, marker=marker, zorder=3)
                label(ax, x+449+85*j, y, f"{r[count]}/{r[n]}", 11, c, True, "right")
            ax.plot(*zip(*coords), color="#8ca2b2", lw=1.5)
    draw(30, "AASIST false alarms by genuine speaker", "speakers.csv", "aasist",
         "speaker", "fpr", "false_alarms", "n_genuine")
    draw(630, "MMS-300M misses by Azure voice", "voices.csv", "mms",
         "voice", "miss", "misses", "n_spoof")
    rule(ax, 630, 478, 540)
    voices = [r for r in read_csv(folder/"voices.csv") if r['model'] == 'mms']
    top = max((r for r in voices if r['view'] == 'wide16'), key=lambda r: int(r['misses']))
    total = sum(int(r['misses']) for r in voices if r['view'] == 'wide16')
    other = sum(int(r['misses']) for r in voices if r['view'] == 'mulaw' and r['voice'] != top['voice'])
    name = top['voice'].removesuffix('Neural')
    label(ax, 630, 511, f"At 16 kHz, {name} accounted for {top['misses']} of {total} MMS misses.", 11.5, bold=True)
    label(ax, 630, 540, "Under μ-law, the other five voices together accounted", 11.5, MUTED)
    label(ax, 630, 564, f"for {other} misses, compared with {total-int(top['misses'])} at 16 kHz.", 11.5, MUTED)
    rule(ax, 30, 606, 1140)
    label(ax, 30, 635, "The recording setup may vary across speakers. These comparisons cannot isolate the effect of speaker identity.", 11, MUTED)
    fig.savefig(folder/"groups.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT/"korean")
    args = parser.parse_args()
    primary(args.folder)
    variation(args.folder)
    secondary(args.folder)
