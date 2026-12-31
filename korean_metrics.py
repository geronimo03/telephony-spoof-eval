"""Micro error rates, prompt-matched ranks and paired cluster intervals.

The deduplicated table has one synthetic recording per (prompt, voice).
Repeated readings contribute separate genuine observations. Each uses the
same synthetic references for its prompt, only for the ranking diagnostic.
"""
from collections import defaultdict

import numpy as np

VIEWS = ("wide16", "delay16", "band8", "pcm8", "mulaw", "alaw", "level16", "level_mu")
CONTRASTS = (
    ("wide16", "delay16"), ("delay16", "band8"), ("band8", "pcm8"),
    ("pcm8", "mulaw"), ("pcm8", "alaw"), ("wide16", "mulaw"),
    ("wide16", "alaw"), ("wide16", "level16"), ("mulaw", "level_mu"),
    ("level16", "level_mu"),
)
DRAWS = 10_000
SEED = 20261231


def _panel(records):
    """Align every model/view by clip before constructing the prompt join."""
    meta, cells = {}, defaultdict(dict)
    for r in records:
        model, view, clip = r["model"], r["view"], r["clip"]
        who, prompt, voice = r["speaker"], r["prompt"], r["voice"]
        score, decision = float(r["score"]), r["decision"]
        if model not in ("aasist", "mms") or view not in VIEWS:
            raise ValueError("Unexpected model or view")
        if not clip or not prompt or not voice or bool(who) != (voice == "genuine"):
            raise ValueError("Missing ID or inconsistent speaker label")
        if not np.isfinite(score) or not isinstance(decision, (bool, np.bool_)):
            raise ValueError("Expected a finite score and a Boolean decision")
        if meta.setdefault(clip, (who, prompt, voice)) != (who, prompt, voice):
            raise ValueError("Clip identity changed between cells")
        cell = cells[model, view]
        if clip in cell:
            raise ValueError("Duplicate clip in model/view")
        cell[clip] = (score, decision)

    models = sorted({model for model, view in cells})
    if not models or any(cells[m, v].keys() != meta.keys() for m in models for v in VIEWS):
        raise ValueError("Incomplete model/view grid")
    real = sorted(c for c in meta if meta[c][2] == "genuine")
    fake = {(p, v): c for c, (_, p, v) in meta.items() if v != "genuine"}
    prompts = sorted({meta[c][1] for c in real})
    voices = sorted({v for p, v in fake})
    keys = [(p, v) for p in prompts for v in voices]
    if not keys or len(fake) + len(real) != len(meta) or set(keys) != fake.keys():
        raise ValueError("Need exactly one synthetic clip per genuine prompt and voice")

    speaker, speaker_idx = np.unique([meta[c][0] for c in real], return_inverse=True)
    prompt_idx = np.searchsorted(prompts, [meta[c][1] for c in real])
    data = {}
    for key, cell in cells.items():
        g, gd = np.array([cell[c] for c in real]).T
        s, sd = np.array([cell[fake[k]] for k in keys]).T
        paired = s.reshape(len(prompts), len(voices))[prompt_idx]
        rank = (g[:, None] > paired) + 0.5 * (g[:, None] == paired)
        # A True decision means genuine. Count every synthetic source once.
        data[key] = (1.0 - gd, sd.reshape(len(prompts), len(voices)), rank)
    return models, speaker.tolist(), voices, speaker_idx, prompt_idx, data


def _summary(rank, fpr=None, miss=None, **row):
    if fpr is not None:
        row.update(n_genuine=fpr.size, false_alarms=int(fpr.sum()), fpr=100 * float(fpr.mean()))
    if miss is not None:
        row.update(n_spoof=miss.size, misses=int(miss.sum()), miss=100 * float(miss.mean()))
    row.update(n_pairs=rank.size, wins=int((rank == 1).sum()), ties=int((rank == .5).sum()),
               rank=100 * float(rank.mean()))
    return row


def _draws(rng, n):
    # Each row contains multiplicities from n draws of n clusters with replacement.
    return rng.multinomial(n, np.full(n, 1.0 / n), size=DRAWS).astype(float)


def _intervals(rows, name, changes, ids, draws):
    """Preserve micro weighting by resampling cluster numerators AND sizes.

    Each row in changes is a recording (or a unique prompt for misses), with
    fixed voices already averaged. Columns are aligned contrasts across models.
    """
    sums = np.zeros((draws.shape[1], len(rows)))
    np.add.at(sums, ids, np.column_stack(changes))
    total = draws @ np.bincount(ids)
    estimates = 100 * (draws @ sums) / total[:, None]
    for row, (lo, hi) in zip(rows, np.percentile(estimates, [2.5, 97.5], axis=0).T):
        row[name + "_lo"], row[name + "_hi"] = float(lo), float(hi)


def analyze(records):
    """Return four lists of CSV rows for a validated, deduplicated panel.

    Rates are percentages. Contrasts are view minus baseline in percentage
    points. Up/down count individual changes, including any half-rank change.
    Speaker and prompt intervals are separate one-way sensitivity analyses.
    """
    models, speakers, voices, who, prompt, data = _panel(records)
    tables = {k: [] for k in ("overall", "speakers", "voices", "contrasts")}
    changes = defaultdict(list)
    rows = tables["contrasts"]
    for model in models:
        for view in VIEWS:
            fpr, miss, rank = data[model, view]
            cell = dict(model=model, view=view)
            tables["overall"].append(_summary(rank, fpr, miss, **cell))
            for i, speaker in enumerate(speakers):
                mask = who == i
                tables["speakers"].append(_summary(rank[mask], fpr=fpr[mask], speaker=speaker, **cell))
            for j, voice in enumerate(voices):
                tables["voices"].append(_summary(rank[:, j], miss=miss[:, j], voice=voice, **cell))

        for baseline, view in CONTRASTS:
            row = dict(model=model, baseline=baseline, view=view)
            for metric, before, after in zip(("fpr", "miss", "rank"),
                                             data[model, baseline], data[model, view]):
                delta = after - before
                row[metric + "_pp"] = 100 * float(delta.mean())
                row[metric + "_up"] = int((delta > 0).sum())
                row[metric + "_down"] = int((delta < 0).sum())
                if metric == "rank":
                    row["rank_half_up"] = int((delta == .5).sum())
                    row["rank_half_down"] = int((delta == -.5).sum())
                changes[metric].append(delta if delta.ndim == 1 else delta.mean(axis=1))
            rows.append(row)

    rng = np.random.default_rng(SEED)
    by_speaker = _draws(rng, len(speakers))
    by_prompt = _draws(rng, len(np.unique(prompt)))
    _intervals(rows, "fpr_speaker", changes["fpr"], who, by_speaker)
    _intervals(rows, "miss_prompt", changes["miss"], np.arange(by_prompt.shape[1]), by_prompt)
    _intervals(rows, "rank_speaker", changes["rank"], who, by_speaker)
    _intervals(rows, "rank_prompt", changes["rank"], prompt, by_prompt)
    return tables
