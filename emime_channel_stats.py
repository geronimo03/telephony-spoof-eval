"""Paired, exploratory EMIME sensitivity estimates from validated, frozen scores.

All contrasts use the same sorted speaker axis. Subtract speaker vectors before
bootstrapping, including for a contrast of contrasts across detectors.
"""
import numpy as np

from emime_channels import CELLS, SEEDS, views_for_arm
from emime_probes import MODELS, write_csv
from emime_summary import (CONTRASTS, DRAWS, GROUPS, PRIMARY, compare, interval,
                           rounded, speaker_means)

COMPARISONS = {
    **CONTRASTS,
    "post_gain": ("quiet.prefix", "post_double.prefix"),
    "gain_order": ("post_double.prefix", "double.prefix"),
}
NOISY = {
    "snr_fade": ("quiet.prefix", "quiet.snr_faded"),
    "snr_continue": ("quiet.prefix", "quiet.snr_continued"),
    "balance_fade": ("quiet.faded", "quiet.snr_faded"),
    "balance_continue": ("quiet.continued", "quiet.snr_continued"),
}
FOCUS = (*PRIMARY, "tail_content", "post_gain", "gain_order", "snr_fade", "snr_continue")
MODEL_DIFF = "aasist_minus_mms"


def references(arm, channel):
    """Reference cells for effects in this cell. Never duplicate wide16 data."""
    if channel != "wide16":
        yield ("tx10" if arm == "rx10" else arm), "wide16"
    if channel == "band8":
        yield arm, "delay16"
    if channel in ("pcm8", "mulaw", "alaw"):
        yield arm, "band8"
    if channel in ("mulaw", "alaw"):
        yield arm, "pcm8"
    if arm == "rx10":
        yield "tx10", channel
    elif arm == "tx10":
        yield "clean", channel


def estimate(delta, draws):
    lo, hi = interval(delta, draws)
    return dict(delta_pp=delta.mean(), low_pp=lo, high_pp=hi)


def interactions(effects, draws):
    """effects[cell][model] is the vector of paired changes for one outcome."""
    rows, between = [], []
    extended = {
        cell: {**values, MODEL_DIFF: values["aasist"] - values["mms"]}
        for cell, values in effects.items()
    }
    for (arm, channel), values in extended.items():
        between.append(dict(arm=arm, channel=channel, model=MODEL_DIFF,
                            **estimate(values[MODEL_DIFF], draws)))
        for ref_arm, ref_channel in references(arm, channel):
            if ref_arm == "clean" and (ref_arm, ref_channel) not in extended:
                continue  # No residual to balance on a clean view.
            for model, target in values.items():
                ref = extended[ref_arm, ref_channel][model]
                rows.append(dict(arm=arm, channel=channel, ref_arm=ref_arm,
                                 ref_channel=ref_channel, model=model,
                                 target_pp=target.mean(), reference_pp=ref.mean(),
                                 **estimate(target-ref, draws)))
    return rows, between


def primary_rows(tables):
    """One line per natural noisy channel and contrast, with both error costs."""
    def select(rows):
        return {(r["model"], r["channel"], r["contrast"], r["group"]): r
                for r in rows if r["arm"] == "tx10" and r["contrast"] in PRIMARY
                and r["group"] in ("clones", "genuine")}

    error = select(tables["comparisons"])
    rank = select(tables["matched_ranking"])
    for (model, channel, label, group), matched in rank.items():
        summary = dict(model=model, arm="tx10", channel=channel, contrast=label)
        for metric, r in (("miss", error[model, channel, label, group]),
                          ("false_alarm", error[model, channel, label, "genuine"]),
                          ("matched_rank", matched)):
            summary[f"{metric}_before_pct"] = r["start_pct" if metric == "matched_rank" else "from_pct"]
            summary[f"{metric}_after_pct"] = r["stop_pct" if metric == "matched_rank" else "to_pct"]
            for key in ("delta_pp", "low_pp", "high_pp"):
                summary[f"{metric}_{key}"] = r[key]
        yield summary


def summarize(speakers, scores, out):
    """Use emime_summary.manifest() and a complete, hash-validated score grid.

    scores[clip, seed, arm, channel, level, end][model] is a float.
    Rates use each genuine recording once per seed. Only matched ranking
    reuses that recording for each of the four corresponding clone comparisons.
    """
    names = sorted(speakers)
    clips = [row for name in names for row in speakers[name]]
    genuine = {r["pair"]: r["clip"] for r in clips if r["system"] == "genuine"}
    size = len(names)
    draws = np.random.default_rng(28266).integers(size, size=(DRAWS, size))
    tables = {k: [] for k in ("comparisons", "matched_ranking", "by_speaker",
                             "interactions", "model_differences")}
    effects = {}
    for arm, channel in CELLS:
        seeds = SEEDS[:1] if arm == "clean" else SEEDS[1:]
        # Build scores once in manifest/seed order. All groups, including the
        # aggregate, have the same speakers by the complete-block manifest.
        trials = [(r, s) for r in clips for s in seeds]
        idx = {(r["clip"], s): i for i, (r, s) in enumerate(trials)}
        real_idx = np.array([idx[genuine[r["pair"]], s] for r, s in trials])
        system = np.array([r["system"] for r, _ in trials])
        ids = np.array([r["speaker"] for r, _ in trials])
        for model in MODELS:
            values = {
                f"{level}.{end}": np.array([
                    scores[r["clip"], s, arm, channel, level, end][model]
                    for r, s in trials], dtype=float)
                for level, end in views_for_arm(arm)
            }
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"Nonfinite score for {model} {arm} {channel}")
            for group, systems in GROUPS.items():
                mask = np.isin(system, systems)
                who = ids[mask]
                if list(np.unique(who)) != names:
                    raise ValueError(f"Speaker mismatch in {group}")
                real = group == "genuine"
                z = {view: v[mask] for view, v in values.items()}
                if not real:
                    rank = {}
                    for view, v in z.items():
                        matched = values[view][real_idx[mask]]
                        rank[view] = speaker_means(100*(matched > v) + 50*(matched == v), who)
                contrasts = COMPARISONS if arm == "clean" else {**COMPARISONS, **NOISY}
                for label, (a, b) in contrasts.items():
                    meta = dict(arm=arm, channel=channel, model=model, group=group,
                                contrast=label, start=a, stop=b)
                    stats, error, gross, movement = compare(z[a], z[b], who, real, model, draws)
                    tables["comparisons"].append(dict(**meta, **stats))
                    changes = {"false_alarm" if real else "miss": error}
                    if not real:
                        change = rank[b] - rank[a]
                        changes["matched_rank"] = change
                        tables["matched_ranking"].append(dict(
                            **meta, trials=len(who), speakers=size, start_pct=rank[a].mean(),
                            stop_pct=rank[b].mean(), **estimate(change, draws)))
                    if label not in FOCUS:
                        continue
                    for i, name in enumerate(names):
                        tables["by_speaker"].append(dict(
                            **meta, speaker=name, trials=int((who == name).sum()),
                            delta_pp=error[i], flip_pct=gross[i], score_delta=movement[i],
                            rank_delta_pp="" if real else changes["matched_rank"][i]))
                    for metric, vector in changes.items():
                        cells = effects.setdefault((group, label, metric), {})
                        cells.setdefault((arm, channel), {})[model] = vector

    for (group, label, metric), cells in effects.items():
        meta = dict(group=group, contrast=label, metric=metric, speakers=size)
        paired, between = interactions(cells, draws)
        for table, rows in (("interactions", paired), ("model_differences", between)):
            tables[table].extend(dict(**meta, **row) for row in rows)
    tables["primary"] = list(primary_rows(tables))
    out.mkdir(exist_ok=True, parents=True)
    for table, records in tables.items():
        write_csv(out / f"{table}.csv", [rounded(row) for row in records])
