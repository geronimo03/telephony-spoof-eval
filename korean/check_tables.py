"""Reconcile published aggregate counts without a model, audio or dependencies."""
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWS = ('wide16', 'delay16', 'band8', 'pcm8', 'mulaw', 'alaw', 'level16', 'level_mu')


def read(name):
    with (HERE / (name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def check(value, expected, context):
    if not math.isclose(float(value), expected, abs_tol=2.e-6):
        raise ValueError(f'{context}: {value} vs {expected}')


def select(rows, model, view):
    return [r for r in rows if r['model'] == model and r['view'] == view]


def verify_rates(row):
    for n, errors, rate in [('n_genuine', 'false_alarms', 'fpr'), ('n_spoof', 'misses', 'miss')]:
        if n in row:
            check(row[rate], 100*int(row[errors])/int(row[n]), rate)
    if 'n_pairs' in row:
        check(row['rank'], 100*(int(row['wins'])+.5*int(row['ties']))/int(row['n_pairs']), 'rank')


def main():
    speakers, voices, systems = map(read, ['speakers', 'voices', 'systems'])
    for row in speakers + voices + systems:
        verify_rates(row)
    for primary in [True, False]:
        overall = read('overall' if primary else 'speechfake')
        changes = read('contrasts' if primary else 'speechfake_changes')
        check(len(overall), 16, 'overview rows')
        check(len(changes), 20, 'contrasts')
        for model in ['aasist', 'mms']:
            views = {}
            for view in VIEWS:
                row, = select(overall, model, view)
                verify_rates(row)
                views[view] = row
                check(row['n_genuine'], 457 if primary else 100, 'genuine count')
                check(row['n_spoof'], 2538 if primary else 100, 'spoof count')
                synth = select(voices if primary else systems, model, view)
                check(len(synth), 6 if primary else 5, 'synthetic groups')
                for k in ['n_spoof', 'misses']:
                    check(row[k], sum(int(r[k]) for r in synth), k)
                if primary:
                    real = select(speakers, model, view)
                    check(len(real), 10, 'speaker groups')
                    for k in ['n_genuine', 'false_alarms']:
                        check(row[k], sum(int(r[k]) for r in real), k)
                    check(row['n_pairs'], 2742, 'matched comparisons')
                    for group in (real, synth):
                        for k in ['n_pairs', 'wins', 'ties']:
                            check(row[k], sum(int(r[k]) for r in group), k)
                else:
                    check(row['auroc'], sum(float(r['auroc']) for r in synth)/5, 'macro AUROC')
            for change in [c for c in changes if c['model'] == model]:
                before, after = views[change['baseline']], views[change['view']]
                for field, n in [('fpr', 'n_genuine'), ('miss', 'n_spoof'), ('rank', 'n_pairs')]:
                    if n not in after:
                        continue
                    diff = int(change[field+'_up']) - int(change[field+'_down'])
                    if field == 'rank':
                        diff -= .5*(int(change['rank_half_up']) - int(change['rank_half_down']))
                    check(change[field+'_pp'], 100*diff/int(after[n]), 'net transitions')
                    check(change[field+'_pp'], float(after[field])-float(before[field]), 'rate change')
    print('OK: both corpora, both detectors, eight views, subgroup counts and transitions.')


if __name__ == '__main__':
    main()
