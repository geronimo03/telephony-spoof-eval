"""Validate dual-detector trials and summarize within-speaker contrasts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from emime_probes import (MODELS, OUT, SEEDS, SYSTEMS, VIEWS, inputs,
                          read_csv, sha, write_csv)
from repeat_noise import THRESHOLDS

PRIMARY = ("double", "continue", "fade")
CONTRASTS = {
    "double": ("quiet.prefix", "double.prefix"),
    "continue": ("quiet.prefix", "quiet.continued"),
    "fade": ("quiet.prefix", "quiet.faded"),
    "median_gain": ("quiet.prefix", "median.prefix"),
    "median_continue": ("median.prefix", "median.continued"),
    "median_fade": ("median.prefix", "median.faded"),
    "reference_continue": ("reference.prefix", "reference.continued"),
    "reference_fade": ("reference.prefix", "reference.faded"),
    "tail_content": ("quiet.faded", "quiet.continued"),
    "continued_gain": ("quiet.continued", "median.continued"),
    "faded_gain": ("quiet.faded", "median.faded"),
}
SETS = {"clean": SEEDS[:1], "10dB": SEEDS[1:]}
V = [f"{level}.{end}" for level, end in VIEWS]
GROUPS = {"clones": SYSTEMS[1:], **{s: (s,) for s in SYSTEMS}}
DRAWS = 10000


def manifest():
    rows = read_csv(OUT / "manifest.csv")
    for key in ("clip", "file", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key}")
    groups = defaultdict(list)
    speakers = defaultdict(list)
    for row in rows:
        groups[row["pair"]].append(row)
        speakers[row["speaker"]].append(row)
    if len(groups) != 37 or len(speakers) != 13 or len(rows) != 185:
        raise ValueError("Unexpected cohort")
    for block in groups.values():
        if (Counter(r["system"] for r in block) != Counter(SYSTEMS)
                or len({(r["language"], r["speaker"]) for r in block}) != 1):
            raise ValueError("Incomplete or mismatched block")
    return dict(sorted(speakers.items()))


def trials(rows):
    for r in rows:
        for seed in SEEDS:
            for level, end in VIEWS:
                yield r["clip"], seed, level, end


def load(path, fields, rows):
    data = {}
    for r in read_csv(path):
        key = r["clip"], int(r["seed"]), r["level"], r["end"]
        if key in data or not all(np.isfinite(float(r[f])) for f in fields):
            raise ValueError(f"Invalid score or duplicate at {key}")
        data[key] = r
    if data.keys() != set(trials(rows)):
        raise ValueError(f"Incomplete grid in {path}")
    return data


def assemble(folder, speakers):
    """Match raw score files by key and independently regenerate every input hash."""
    parts, digests = {}, []
    for speaker, rows in speakers.items():
        raw = [load(folder/f"{m}-{speaker}.csv", ("score",), rows) for m in MODELS]
        combined = []
        for row in rows:
            hashes = []
            for key, y in inputs(row).items():
                k = (row["clip"], *key)
                digest = sha(y.tobytes())
                if any(d[k]["input_sha256"] != digest for d in raw):
                    raise ValueError(f"Input mismatch at {k}")
                hashes.append(bytes.fromhex(digest))
                combined.append(dict(clip=k[0], seed=k[1], level=k[2], end=k[3],
                                     aasist=raw[0][k]["score"], mms=raw[1][k]["score"]))
            digests.append(dict(clip=row["clip"], views=len(hashes), sha256=sha(b"".join(hashes))))
        parts[speaker] = combined
    (OUT/"scores").mkdir(exist_ok=True)
    for speaker, combined in parts.items():
        write_csv(OUT/"scores"/f"{speaker}.csv", combined)
    write_csv(OUT/"inputs.csv", digests)


def check_audio(speakers):
    """Independently check pairing and RMS on the saved float32 input grid."""
    seen, digests, snrs = set(), [], []
    for rows in speakers.values():
        for row in rows:
            clip = row["clip"]
            views = inputs(row)
            hashes = [bytes.fromhex(sha(y.tobytes())) for y in views.values()]
            seen.update(hashes)
            digests.append(dict(clip=clip, views=str(len(hashes)), sha256=sha(b"".join(hashes))))
            for seed in SEEDS:
                y = views[seed, "quiet", "prefix"]
                if not np.array_equal(2*y, views[seed, "double", "prefix"]):
                    raise ValueError(f"Gain mismatch on {clip}")
                if seed == -1:
                    continue
                values = []
                for end in ("prefix", "continued", "faded"):
                    clean = views[-1, "quiet", end].astype(float)
                    noise = views[seed, "quiet", end] - clean
                    values.append(10*np.log10(np.mean(clean**2)/np.mean(noise**2)))
                if abs(values[0]-10) > 1e-5:
                    raise ValueError(f"SNR mismatch on {clip}")
                snrs.append(values)
    if digests != read_csv(OUT/"inputs.csv") or len(seen) != len(digests)*len(VIEWS)*len(SEEDS):
        raise ValueError("Mismatched or repeated input")
    print(len(seen), "distinct verified inputs")
    print("Min / median / max SNR in dB for prefix, continued, faded")
    print(np.percentile(snrs, [0, 50, 100], axis=0).round(3))


def speaker_means(x, ids):
    return np.array([np.mean(x[ids == s]) for s in np.unique(ids)])


def interval(means, draws):
    return np.percentile(means[draws].mean(axis=1), [2.5, 97.5])


def rounded(row):
    return {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()}


def compare(v0, v1, ids, genuine, model, draws):
    # Columns are aligned by recording and seed before grouping by speaker.
    err = (np.stack([v0, v1]) >= THRESHOLDS[model]) != genuine
    before, after = err.astype(int)
    diff = after - before
    errors = speaker_means(100*diff, ids)
    movement = speaker_means(v1-v0, ids)
    gross = speaker_means(100*np.abs(diff), ids)
    elo, ehi = interval(errors, draws)
    slo, shi = interval(movement, draws)
    result = dict(trials=len(ids), newly_wrong=int((diff > 0).sum()), corrected=int((diff < 0).sum()),
                  from_pct=speaker_means(100*before, ids).mean(), to_pct=speaker_means(100*after, ids).mean(),
                  delta_pp=errors.mean(), low_pp=elo, high_pp=ehi, flip_pct=gross.mean(),
                  speakers=len(errors), any_flip=int((gross > 0).sum()),
                  fewer_errors=int((errors < 0).sum()), more_errors=int((errors > 0).sum()),
                  score_delta=movement.mean(), score_low=slo, score_high=shi,
                  score_down=int((movement < 0).sum()), score_up=int((movement > 0).sum()),
                  mean_abs_score_change=speaker_means(abs(v1-v0), ids).mean())
    return result, errors, gross, movement


def ranks(clips, scores):
    """Secondary diagnostic. Pair one genuine target with its own four clones."""
    genuine = {r["pair"]: r["clip"] for r in clips if r["system"] == "genuine"}
    rows = []
    for channel, seeds in SETS.items():
        for group, systems in GROUPS.items():
            if group == "genuine":
                continue
            pairs = [(r["speaker"], genuine[r["pair"]], r["clip"], s)
                     for r in clips if r["system"] in systems for s in seeds]
            ids = np.array([p[0] for p in pairs])
            n = len(np.unique(ids))
            draws = np.random.default_rng(28266).integers(n, size=(DRAWS, n))
            for model in MODELS:
                rates = {}
                for view in V:
                    gap = np.array([float(scores[g, s, view][model])-float(scores[f, s, view][model])
                                    for _, g, f, s in pairs])
                    rates[view] = speaker_means(100*(gap > 0) + 50*(gap == 0), ids)
                for label in PRIMARY:
                    a, b = CONTRASTS[label]
                    delta = rates[b]-rates[a]
                    low, high = interval(delta, draws)
                    rows.append(dict(model=model, noise=channel, group=group, contrast=label,
                                     start_pct=rates[a].mean(), stop_pct=rates[b].mean(),
                                     change_pp=delta.mean(), low_pp=low, high_pp=high))
    write_csv(OUT/"matched_ranking.csv", [rounded(r) for r in rows])


def summarize(speakers):
    scores = {}
    for speaker, rows in speakers.items():
        for (clip, seed, level, end), r in load(OUT/"scores"/f"{speaker}.csv", MODELS, rows).items():
            scores[clip, seed, f"{level}.{end}"] = r
    clips = [r for rows in speakers.values() for r in rows]
    ranks(clips, scores)
    comparisons, rates, by_speaker, by_language = [], [], [], []
    for language in ("all", "en", "zh"):
        subset = [r for r in clips if language == "all" or r["language"] == language]
        names = sorted({r["speaker"] for r in subset})
        draws = np.random.default_rng(28266).integers(len(names), size=(DRAWS, len(names)))
        for group, systems in GROUPS.items():
            if language != "all" and group not in ("genuine", "clones"):
                continue
            selected = [r for r in subset if r["system"] in systems]
            for channel, seeds in SETS.items():
                if language != "all" and channel == "clean":
                    continue
                ids = np.repeat([r["speaker"] for r in selected], len(seeds))
                for model in MODELS:
                    meta = dict(model=model, noise=channel, group=group)
                    values = {view: np.array([float(scores[r["clip"], s, view][model])
                                             for r in selected for s in seeds]) for view in V}
                    genuine = group == "genuine"
                    if language == "all":
                        for view, z in values.items():
                            mistakes = (z >= THRESHOLDS[model]) != genuine
                            rates.append(dict(**meta, view=view, clips=len(selected), trials=len(ids),
                                              errors=int(mistakes.sum()), pooled_pct=100*mistakes.mean(),
                                              speaker_pct=speaker_means(100*mistakes, ids).mean()))
                    for label, (a, b) in CONTRASTS.items():
                        if language != "all" and label not in PRIMARY:
                            continue
                        stats, change, gross, shift = compare(values[a], values[b], ids, genuine, model, draws)
                        result = dict(**meta, contrast=label, start=a, stop=b, **stats)
                        if language != "all":
                            by_language.append(dict(language=language, **result))
                            continue
                        comparisons.append(result)
                        if channel == "10dB" and label in PRIMARY:
                            for i, name in enumerate(names):
                                by_speaker.append(dict(**meta, contrast=label, speaker=name,
                                                       trials=int((ids == name).sum()), delta_pp=change[i],
                                                       flip_pct=gross[i], score_delta=shift[i]))
    for name, rows in [("comparisons", comparisons), ("rates", rates),
                       ("by_speaker", by_speaker), ("by_language", by_language)]:
        write_csv(OUT/f"{name}.csv", [rounded(r) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assemble", type=Path, help="Combine freshly generated raw score files first")
    p.add_argument("--check-audio", action="store_true", help="Regenerate and check all audio inputs")
    args = p.parse_args()
    speakers = manifest()
    if args.assemble:
        assemble(args.assemble, speakers)
    if args.check_audio:
        check_audio(speakers)
    summarize(speakers)
