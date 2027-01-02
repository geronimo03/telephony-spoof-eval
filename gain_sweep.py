"""Run from the root of experiment/korean-antispoof. No model imports during analysis."""
import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

LEVELS = (-42, -36, -30, -24)
GRIDS = {'primary': LEVELS, 'secondary': (*LEVELS, -20)}
REF = -30
PATHS = ('wide16', 'pcm8', 'mulaw', 'alaw')
ARMS = (*PATHS, 'post_mulaw', 'post_alaw')


class Exclude(ValueError):
    pass


def db(x):
    r = np.sqrt(np.mean(x.astype(float)**2))
    if not np.isfinite(r) or r == 0:
        raise Exclude('silent_or_invalid')
    return 20*np.log10(r)


def scale(x, target):
    y = (x.astype(float)*10**((target-db(x))/20)).astype('<f4')
    if np.abs(y).max() > 0.98:
        raise Exclude('headroom')
    return y


def window(x):
    x = np.asarray(x, dtype='<f4')
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or np.abs(x).max() > 1:
        raise Exclude('invalid_source')
    i = max(0, (len(x)-32000)//2)
    y = np.resize(x, 32000) if len(x)<32000 else x[i:i+32000]
    if np.abs(y).max() >= 32767/32768:
        raise Exclude('source_rail')
    return y


def render(x, transmit, levels=LEVELS):
    y = window(x)
    source = db(y)
    waves, metadata = [], []
    anchors = {}

    def add(arm, level, wave, gain):
        peak = float(np.abs(wave).max())
        if peak >= 1 or not np.isfinite(peak):
            raise Exclude('output_peak')
        waves.append(wave)
        metadata.append(dict(arm=arm, level=level, original_db=source,
                             gain_db=gain, received_db=db(wave), peak=peak,
                             digest=hashlib.sha256(wave.tobytes()).hexdigest()))

    for level in (None, *levels):
        z = y if level is None else scale(y, level)
        for arm in PATHS:
            s = transmit(z, arm)
            if s.pcm_saturated:
                raise Exclude('pcm_saturation')
            add(arm, level, s.wave, db(z)-source)
            if level == REF:
                anchors[arm] = s.wave
    for arm in ('mulaw', 'alaw'):
        for level in levels:
            a = anchors[arm]
            add('post_'+arm, level, scale(a, level), level-db(a))
    return np.stack(waves), metadata


def run(args):
    import korean_run as k
    if args.sf is None:
        rows, read, corpus = k.panel(), k.decode, 'MiniIMin'
        genuine = lambda r: r['voice'] == 'genuine'
    else:
        import korean_speechfake as sf
        rows, read, corpus = sf.panel(args.sf), sf.decode, 'SpeechFake'
        genuine = lambda r: r['system'] == sf.SYSTEMS[0]
    model = args.task
    scoring = model != 'audit'
    if scoring:
        pilot = k.ROOT.parent/'AntiDeepfake'
        k.check_pilot(pilot)
        if model == 'aasist':
            import aasist_adapter  # load before pilot modules
        k.protocol(pilot)
        scorer = k.setup_model(SimpleNamespace(model=model, threads=3, pilot_repo=pilot,
                               batch_size=1 if model=='aasist' else 8,
                               checkpoint=k.ROOT.parent/'model.safetensors'))
    folder = args.out / args.profile
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{corpus}_{model}.csv'
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = None
        for row in rows:
            ident = row['id']
            base = dict(corpus=corpus, model=model, clip=ident['clip'],
                        prompt=ident.get('prompt',''), real=int(genuine(ident)),
                        group=ident.get('system') or ident.get('speaker') or ident.get('voice'),
                        threshold=k.THRESHOLDS.get(model), excluded='')
            try:
                waves, meta = render(read(row), k.transmit, GRIDS[args.profile])
            except Exclude as e:
                base['excluded'] = str(e)
                meta, scores = [{}], [None]
            else:
                scores = scorer(waves) if scoring else [None]*len(meta)
                if scoring and (scores.shape != (len(meta),) or not np.isfinite(scores).all()):
                    raise ValueError('Invalid score vector')
            if writer is None:
                writer = csv.DictWriter(f, list(base)+'arm level original_db gain_db received_db peak digest score'.split())
                writer.writeheader()
            for m, score in zip(meta, scores):
                writer.writerow(dict(**base, **m, score=score))
    path.with_suffix('.tmp').replace(path)


ID = ['corpus', 'clip']
VIEW = ID + ['arm', 'level']
LABELS = ['real', 'prompt', 'group']
PANELS = {'MiniIMin': {1: 457, 0: 2538}, 'SpeechFake': {1: 100, 0: 100}}


def read_table(path, levels):
    """Validate a complete audit or score file before selecting any subset."""
    import pandas as pd
    corpus, model = path.stem.split('_')
    raw = pd.read_csv(path, keep_default_na=False, float_precision='round_trip',
                      dtype={'clip': str, 'prompt': str, 'group': str}, low_memory=False)
    if (raw.empty or not raw.corpus.eq(corpus).all() or not raw.model.eq(model).all()
            or not raw.real.isin([0, 1]).all() or raw['clip'].eq('').any()):
        raise ValueError(f'Incorrect panel or identity in {path}')
    if raw.groupby(ID)[LABELS + ['excluded']].nunique().gt(1).any().any():
        raise ValueError('Conflicting class, group, prompt or inclusion status')
    ids = raw.drop_duplicates(ID).copy()
    d = raw[raw.excluded == ''].copy()
    d['level'] = pd.to_numeric(d.level.replace('', '0'))
    expected = {(a, l) for a in ARMS for l in levels} | {(a, 0) for a in PATHS}
    if (raw[raw.excluded != ''].duplicated(ID).any() or d.duplicated(VIEW).any()
            or set(zip(d.arm, d.level)) != expected
            or not d.groupby(ID).size().eq(len(expected)).all()
            or not d.digest.str.fullmatch('[0-9a-f]{64}').all()):
        raise ValueError(f'Incomplete or invalid grid in {path}')
    numeric = ['received_db', 'original_db']
    if model != 'audit':
        numeric += ['score', 'threshold']
    for col in numeric:
        d[col] = d[col].astype(float)
        if not np.isfinite(d[col]).all():
            raise ValueError(col)
    return ids, d


def same_inputs(left, right):
    """Require a one-to-one match, including all original and post-codec views."""
    cols = LABELS + ['digest']
    a = left.set_index(VIEW)[cols].sort_index()
    b = right.set_index(VIEW)[cols].sort_index()
    if not a.equals(b):
        raise ValueError('Input, label or view mismatch')


def analyze(folder, levels=LEVELS):
    import pandas as pd
    files = sorted(p for p in folder.glob('*.csv') if p.stem.endswith(('_aasist','_mms')))
    if not files:
        raise ValueError('No score files')
    tables = [read_table(p, levels) for p in files]
    ids, d = [pd.concat(parts, ignore_index=True) for parts in zip(*tables)]
    if (ids.groupby(ID)[LABELS + ['excluded']].nunique().gt(1).any().any()
            or ids.groupby('corpus').model.nunique().to_dict() !=
            ids.groupby(ID).size().groupby(level=0).min().to_dict()
            or d.groupby('model').threshold.nunique().max() != 1
            or d.groupby(VIEW).digest.nunique().max() != 1):
        raise ValueError('Different cohorts, inputs or thresholds')
    ids.groupby(['corpus','model','real','excluded']).size().to_csv(folder/'coverage.csv')
    return summarize(d, folder, levels)


def summarize(d, folder, levels):
    import pandas as pd
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    d = d.copy()
    d['accept'] = d.score >= d.threshold
    d['error'] = d['accept'] != d.real
    group = ['corpus','model','arm']
    unit = group+['clip']
    ref = d[d.level==REF][unit+['score','accept']].rename(columns={'score':'baseline','accept':'before'})
    d = d.merge(ref,on=unit,validate='many_to_one')
    d['delta'] = d.score-d.baseline
    d['abs_delta'] = d.delta.abs()
    d['flip'] = d['accept'] != d.before
    d['to_fake'] = d.flip & d.before
    d['to_real'] = d.flip & ~d.before
    d[d.level==0].groupby(group+['real']).agg(
        n=('clip','size'), error_rate=('error','mean'), flip_vs_ref=('flip','mean'),
        mean_score=('score','mean')).to_csv(folder/'original.csv')
    grid = d[d.level!=0]
    curve = grid.groupby(group+['real','level']).agg(
        n=('clip','size'), mean_score=('score','mean'), median_score=('score','median'),
        mean_delta=('delta','mean'), mean_abs_delta=('abs_delta','mean'),
        flip_rate=('flip','mean'), to_fake=('to_fake','mean'), to_real=('to_real','mean'),
        error_rate=('error','mean'), received_db=('received_db','mean')).reset_index()
    curve.to_csv(folder/'curves.csv',index=False)
    grid.groupby(unit+['real']).flip.max().groupby(level=[0,1,2,4]).mean().to_csv(folder/'any_flip.csv')
    ranks = []
    for key,g in d[d.corpus=='MiniIMin'].groupby(group+['level']):
        pairs = g[g.real==1].merge(g[g.real==0],on='prompt')
        if pairs.empty:
            continue
        def win(diff):
            return ((diff>0).mean()+0.5*(diff==0).mean())
        ranks.append((*key,len(pairs),win(pairs.score_x-pairs.score_y),
                      win(pairs.original_db_y-pairs.original_db_x)))
    pd.DataFrame(ranks,columns=group+['level','pairs','rank','source_quiet_rank']).to_csv(
        folder/'rank.csv',index=False)
    for (corpus,model),g in curve.groupby(['corpus','model']):
        fig,axes = plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
        for (real,arm),part in g.groupby(['real','arm']):
            for ax,col in zip(axes[int(real)],['mean_score','flip_rate']):
                ax.plot(part.level,part[col],'.-',label=arm)
                ax.set_title(('Genuine' if real else 'Synthetic')+' / '+col)
                ax.set_xlabel('Target RMS (dBFS)')
                ax.set_xticks(levels)
                ax.grid(alpha=.2)
        for ax in axes[:,0]:
            ax.axhline(d[d.model==model].threshold.iloc[0],ls=':',color='black')
        for ax in axes[:,1]:
            ax.set_ylim(-.02,1.02)
        axes[0,1].legend(fontsize=8,ncol=2)
        fig.suptitle(f'{corpus} / {model} / reference {REF} dBFS')
        fig.savefig(folder/f'{corpus}_{model}.png',dpi=150)
        plt.close(fig)
    return d


def audit_summary(root, panels=PANELS):
    """Join on corpus and audio SHA-256. Counts never define membership."""
    import pandas as pd
    output = root / 'common'
    output.mkdir(parents=True, exist_ok=True)
    results, members, audits = [], [], {}
    for corpus, counts in panels.items():
        tables = {}
        for profile, levels in GRIDS.items():
            ids, data = read_table(root/profile/f'{corpus}_audit.csv', levels)
            if ids.real.value_counts().to_dict() != counts:
                raise ValueError(f'Unexpected source panel for {corpus}')
            tables[profile] = ids.set_index(ID).sort_index()
            audits[profile, corpus] = data
        a, b = tables['primary'], tables['secondary']
        if not a[LABELS].equals(b[LABELS]):
            raise ValueError('Unmatched source IDs or labels')
        kept_a, kept_b = a.excluded.eq(''), b.excluded.eq('')
        if (kept_b & ~kept_a).any():
            raise ValueError('Secondary panel is not a subset of primary')
        common = a.loc[kept_a & kept_b, LABELS].reset_index()
        members.append(common)
        left = audits['primary', corpus].merge(common[ID], on=ID, validate='many_to_one')
        right = audits['secondary', corpus]
        same_inputs(left, right[right.level != -20])
        for profile, ids in tables.items():
            data = audits[profile, corpus]
            original = data[(data.arm == 'wide16') & (data.level == 0)]
            stats = dict(pairs='', quiet_rank_pct='')
            if corpus == 'MiniIMin':
                pairs = original[original.real == 1].merge(original[original.real == 0], on='prompt')
                diff = pairs.original_db_y - pairs.original_db_x
                stats = dict(pairs=len(pairs), quiet_rank_pct=round(
                    100*((diff > 0).mean()+0.5*(diff == 0).mean()), 6))
            for real in (1, 0):
                reasons = ids.loc[ids.real == real, 'excluded']
                n = len(reasons)
                lost = int(reasons.ne('').sum())
                causes = {r: int(reasons.eq(r).sum()) for r in
                          ('source_rail','headroom','output_peak','pcm_saturation','silent_or_invalid','invalid_source')}
                if sum(causes.values()) != lost:
                    raise ValueError('Unknown exclusion reason')
                results.append(dict(corpus=corpus, profile=profile, upper_dbfs=max(GRIDS[profile]),
                                    label='genuine' if real else 'synthetic', total=n,
                                    retained=n-lost, excluded=lost, excluded_pct=round(100*lost/n, 4),
                                    common=int(common.real.eq(real).sum()), **causes, **stats))
    cohort = pd.concat(members, ignore_index=True)
    cohort.to_csv(output/'members.csv', index=False)
    report = pd.DataFrame(results)
    report.to_csv(output/'gain_audit.csv', index=False)
    print(report.to_string(index=False))
    print('Common recordings:', len(cohort))
    return cohort, audits


def paired_endpoints(d):
    """Use one secondary run for both endpoints to avoid cross-run batch effects."""
    unit = ['corpus','model','arm','real','clip']
    grid = d[d.level != 0]
    pairs = grid[grid.level == -24].set_index(unit)[['score','accept','error']].join(
        grid[grid.level == -20].set_index(unit)[['score','accept','error']],
        how='inner', lsuffix='_24', rsuffix='_20', validate='one_to_one')
    pairs['delta'] = pairs.score_20 - pairs.score_24
    pairs['abs_delta'] = pairs.delta.abs()
    pairs['flip'] = pairs.accept_20 != pairs.accept_24
    pairs['new_error'] = pairs.error_20 & ~pairs.error_24
    pairs['resolved'] = pairs.error_24 & ~pairs.error_20
    pairs['any_24'] = grid[grid.level != -20].groupby(unit).flip.max()
    pairs['any_20'] = grid.groupby(unit).flip.max()
    pairs['extra_flip'] = pairs.any_20 & ~pairs.any_24
    return pairs.groupby(level=unit[:-1]).agg(
        n=('delta','size'), mean_score_delta=('delta','mean'), mean_abs_delta=('abs_delta','mean'),
        flip_rate=('flip','mean'), new_errors=('new_error','sum'), resolved=('resolved','sum'),
        error_24=('error_24','mean'), error_20=('error_20','mean'),
        any_flip_24=('any_24','mean'), any_flip_20=('any_20','mean'),
        additional_flips=('extra_flip','sum'))


def compare(root, panels=PANELS, models=('aasist','mms')):
    """Read saved scores only. Reject missing panels, altered audio or threshold changes."""
    import pandas as pd
    cohort, audits = audit_summary(root, panels)
    output = root/'common'
    matched = {}
    for profile, levels in GRIDS.items():
        folder = root/profile
        for corpus in panels:
            for model in models:
                if not (folder/f'{corpus}_{model}.csv').is_file():
                    raise ValueError(f'Missing scores for {profile}/{corpus}/{model}')
        d = analyze(folder, levels)
        expected = pd.concat([audits[profile, c] for c in panels], ignore_index=True)
        for model in models:
            same_inputs(expected, d[d.model == model])
        selected = d.merge(cohort[ID], on=ID, validate='many_to_one')
        if set(selected.model) != set(models):
            raise ValueError('Unexpected model')
        matched[profile] = selected
    a, b = matched['primary'], matched['secondary']
    shared = a.merge(b[b.level != -20], on=VIEW+['model','real'], validate='one_to_one')
    if len(shared) != len(a) or not shared.threshold_x.eq(shared.threshold_y).all():
        raise ValueError('Unmatched scores or thresholds')
    shared['abs_diff'] = (shared.score_y-shared.score_x).abs()
    shared['disagree'] = shared.accept_x != shared.accept_y
    shared.groupby(['corpus','model','arm','real','level']).agg(
        n=('clip','size'), max_abs_score_diff=('abs_diff','max'),
        decision_disagreements=('disagree','sum')).to_csv(output/'repeat_check.csv')
    for profile, frame in matched.items():
        summarize(frame.drop(columns=['baseline','before']), output/profile, GRIDS[profile])
    paired_endpoints(b).to_csv(output/'paired_endpoints.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['audit','aasist','mms','analyze','audit-summary','compare'])
    parser.add_argument('--profile', choices=GRIDS, default='primary')
    parser.add_argument('--sf',type=Path,help='SpeechFake folder instead of MiniIMin')
    parser.add_argument('--out',type=Path,default=Path('runs/gain'))
    args = parser.parse_args()
    if args.task == 'audit-summary':
        audit_summary(args.out)
    elif args.task == 'compare':
        compare(args.out)
    elif args.task == 'analyze':
        analyze(args.out / args.profile, GRIDS[args.profile])
    else:
        run(args)
