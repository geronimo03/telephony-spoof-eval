"""Validate complete score grids against source manifests and export aggregate tables."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from emime_probes import ROOT, read_csv, sha, write_csv
from korean_run import PILOT, RUN, SHARDS, THRESHOLDS, VIEWS, panel
import korean_metrics
import korean_speechfake as sfk

OUT = ROOT/'korean'
AUDIT = ('samples', 'wrapped', 'rms_db', 'peak', 'limited', 'gain',
         'pcm_sat', 'level_sat', 'window', 'inputs')


def checked_part(path, model, expected):
    meta = json.loads(path.with_suffix('.json').read_text())
    checks = dict(sha256=sha(path.read_bytes()), pilot=PILOT['pilot_commit'], model=model,
                  threshold=THRESHOLDS[model], items=len(expected), batch=1 if model == 'aasist' else 8)
    if any(meta[k] != v for k, v in checks.items()):
        raise ValueError('Inconsistent score manifest')
    rows = read_csv(path)
    if len(rows) != len(expected):
        raise ValueError('Incomplete score file')
    for r, exp in zip(rows, expected):
        if (any(r[k] != v for k, v in exp['id'].items())
                or set(r) != set(exp['id']).union(AUDIT, VIEWS)):
            raise ValueError('Score grid or label mismatch')
        if not all(re.fullmatch('[a-f0-9]{64}', r[k]) for k in ('window', 'inputs')):
            raise ValueError('Malformed input digest')
        if not np.isfinite([float(r[k]) for k in (*AUDIT[:-2], *VIEWS)]).all():
            raise ValueError('Nonfinite scores or diagnostics')
        if (int(r['wrapped']) != int(int(r['samples']) < 32000) or int(r['samples']) <= 0
                or int(r['limited']) not in (0, 1) or not 0 < float(r['peak']) <= 1
                or float(r['gain']) <= 0 or min(int(r[k]) for k in ('pcm_sat', 'level_sat')) < 0):
            raise ValueError('Malformed signal diagnostics')
    return rows, meta


def load_parts(parts):
    records, audits, provenance = [], {}, []
    for part, expected in parts:
        for model, threshold in THRESHOLDS.items():
            rows, meta = checked_part(RUN/model/(part+'.csv'), model, expected)
            provenance.append(dict(part=part, **meta))
            for row in rows:
                h = row['clip']
                audit = {k: v for k, v in row.items() if k not in VIEWS}
                if audits.setdefault(h, audit) != audit:
                    raise ValueError('The models did not receive the same inputs')
                ident = {k: v for k, v in audit.items() if k not in AUDIT}
                for view in VIEWS:
                    z = float(row[view])
                    records.append(dict(**ident, model=model, view=view,
                                        score=z, decision=z >= threshold))
    keys = {(r['clip'], r['model'], r['view']) for r in records}
    if len(keys) != len(records) or len(records) != len(audits)*len(THRESHOLDS)*len(VIEWS):
        raise ValueError('Unpaired scores')
    if len({r['commit'] for r in provenance}) != 1:
        raise ValueError('Mix of different scoring commits')
    return records, list(audits.values()), provenance


def auc(real, fake):
    """P(score of random genuine > random spoof) with half-credit for ties."""
    a, b = np.asarray(real)[:, None], np.asarray(fake)[None, :]
    if not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Need two nonempty finite classes')
    return float(100 * ((a > b) + .5*(a == b)).mean())


def speechfake(records):
    totals, detail, changes = [], [], []
    for model in THRESHOLDS:
        predictions = {}
        for view in VIEWS:
            rows = [r for r in records if r['model'] == model and r['view'] == view]
            real = [r for r in rows if r['system'] == 'CommonVoice']
            fake = [r for r in rows if r['system'] != 'CommonVoice']
            if (len(real), len(fake)) != (100, 100):
                raise ValueError('Unbalanced SpeechFake pilot')
            false_alarms = sum(not r['decision'] for r in real)
            predictions[view] = {r['clip']: (r['system'], int(r['decision'])) for r in rows}
            for system in ('pooled', *sfk.SYSTEMS[1:]):
                group = [r for r in fake if system in ('pooled', r['system'])]
                misses = sum(r['decision'] for r in group)
                stat = dict(model=model, view=view, n_spoof=len(group), misses=misses,
                            miss=100*misses/len(group),
                            auroc=auc([r['score'] for r in real], [r['score'] for r in group]))
                if system == 'pooled':
                    totals.append(dict(**stat, n_genuine=len(real), false_alarms=false_alarms,
                                       fpr=100*false_alarms/len(real)))
                else:
                    detail.append(dict(**stat, system=system))
        for base, view in korean_metrics.CONTRASTS:
            d = dict(model=model, baseline=base, view=view)
            for name, genuine in [('fpr', True), ('miss', False)]:
                delta = [(predictions[view][h][1] - old)*(-1 if genuine else 1)
                         for h, (group, old) in predictions[base].items()
                         if (group == 'CommonVoice') == genuine]
                d.update({name+'_up': delta.count(1), name+'_down': delta.count(-1),
                          name+'_pp': 100 * sum(delta)/len(delta)})
            changes.append(d)
    return dict(speechfake=totals, systems=detail, speechfake_changes=changes)


def describe(audits, corpus):
    matched = corpus == 'MiniIMin'
    real = [r for r in audits if (r.get('voice') == 'genuine' if matched
                                  else r['system'] == 'CommonVoice')]
    hashes = {r['clip'] for r in real}
    fake = [r for r in audits if r['clip'] not in hashes]
    result = []
    for label, rows in [('genuine', real), ('spoof', fake)]:
        rms = [float(r['rms_db']) for r in rows]
        result.append(dict(corpus=corpus, label=label, n=len(rows),
                           distinct_windows=len({r['window'] for r in rows}),
                           median_duration_s=np.median([int(r['samples'])/16000 for r in rows]),
                           median_rms_db=np.median(rms), q25_rms_db=np.percentile(rms, 25),
                           q75_rms_db=np.percentile(rms, 75),
                           **{k: sum(int(r[k]) for r in rows)
                              for k in ('wrapped', 'limited', 'pcm_sat', 'level_sat')}))
    # Post hoc nuisance check. A quieter center window gets a higher genuine score.
    def quiet(r):
        return -float(r['rms_db'])
    rank = ''
    if matched:
        rank = np.mean([auc([quiet(r)], [quiet(f) for f in fake if f['prompt'] == r['prompt']])
                        for r in real])
    shortcut = dict(corpus=corpus, score='negative_RMS_dBFS', matched_rank=rank,
                    auroc=auc(list(map(quiet, real)), list(map(quiet, fake))))
    return result, shortcut


def export(tables, folder=OUT):
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write_csv(folder/(key+'.csv'), [
            {k: round(float(v), 6) if key != "provenance" and isinstance(v, (float, np.floating)) else v
             for k, v in row.items()} for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('speechfake', type=Path, help='private directory with manifest.csv')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    primary = panel()
    main_parts = [(f'{i:02}', primary[i::SHARDS]) for i in range(SHARDS)]
    p, a, meta = load_parts(main_parts)
    s, b, sfmeta = load_parts([('speechfake', sfk.panel(args.speechfake))])
    if {r['window'] for r in a}.intersection(r['window'] for r in b):
        raise ValueError('Center windows overlap across sources')
    tables = korean_metrics.analyze(p)
    tables.update(speechfake(s))
    qa, check = describe(a, 'MiniIMin')
    qb, check_b = describe(b, 'SpeechFake')
    tables.update(audit=qa+qb, level_check=[check, check_b], provenance=meta+sfmeta)
    export(tables, args.out)
    print('Verified model scores:', len(p), '+', len(s))
    print('Aggregate outputs:', ', '.join(tables))


if __name__ == '__main__':
    main()
