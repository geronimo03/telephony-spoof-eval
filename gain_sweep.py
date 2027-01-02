"""Run from the root of experiment/korean-antispoof. No model imports during analysis."""
import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

LEVELS = (-42, -36, -30, -24, -20)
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


def render(x, transmit):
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

    for level in (None, *LEVELS):
        z = y if level is None else scale(y, level)
        for arm in PATHS:
            s = transmit(z, arm)
            if s.pcm_saturated:
                raise Exclude('pcm_saturation')
            add(arm, level, s.wave, db(z)-source)
            if level == REF:
                anchors[arm] = s.wave
    for arm in ('mulaw', 'alaw'):
        for level in LEVELS:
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
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out/f'{corpus}_{model}.csv'
    with path.with_suffix('.tmp').open('w', newline='') as f:
        writer = None
        for row in rows:
            ident = row['id']
            base = dict(corpus=corpus, model=model, clip=ident['clip'],
                        prompt=ident.get('prompt',''), real=int(genuine(ident)),
                        group=ident.get('system') or ident.get('speaker') or ident.get('voice'),
                        threshold=k.THRESHOLDS.get(model), excluded='')
            try:
                waves, meta = render(read(row), k.transmit)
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


def analyze(folder):
    import pandas as pd
    import matplotlib.pyplot as plt
    files = [p for p in folder.glob('*.csv') if p.stem.endswith(('_aasist','_mms'))]
    if not files:
        raise ValueError('No score files')
    raw = pd.concat([pd.read_csv(p, keep_default_na=False, dtype={'prompt':str,'clip':str},
                                 float_precision='round_trip') for p in files], ignore_index=True)
    keys = ['corpus','model','clip']
    ids = raw.drop_duplicates(keys)
    ids.groupby(['corpus','model','real','excluded']).size().to_csv(folder/'coverage.csv')
    if ids.groupby(['corpus','clip']).excluded.nunique().max()>1:
        raise ValueError('Exclusions differ')
    d = raw[raw.excluded==''].copy()
    if d.empty:
        raise ValueError('No complete recordings')
    for col in ('score','threshold','received_db','original_db'):
        d[col] = d[col].astype(float)
        if not np.isfinite(d[col]).all():
            raise ValueError(col)
    d['level'] = pd.to_numeric(d.level.replace('',0))
    expected = {(a,l) for a in ARMS for l in LEVELS} | {(a,0) for a in PATHS}
    if (d.duplicated(keys+['arm','level']).any() or
        set(zip(d.arm,d.level))!=expected or
        not d.groupby(keys).size().eq(len(expected)).all() or
        d.groupby('model').threshold.nunique().max()!=1 or
        d.groupby(['corpus','clip','arm','level']).digest.nunique().max()!=1 or
        ids.groupby('corpus').model.nunique().to_dict() !=
        ids.groupby(['corpus','clip']).size().groupby(level=0).min().to_dict()):
        raise ValueError('Incomplete grid, inconsistent inputs or thresholds')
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
                ax.set_xticks(LEVELS)
                ax.grid(alpha=.2)
        for ax in axes[:,0]:
            ax.axhline(d[d.model==model].threshold.iloc[0],ls=':',color='black')
        for ax in axes[:,1]:
            ax.set_ylim(-.02,1.02)
        axes[0,1].legend(fontsize=8,ncol=2)
        fig.suptitle(f'{corpus} / {model} / reference {REF} dBFS')
        fig.savefig(folder/f'{corpus}_{model}.png',dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=['audit','aasist','mms','analyze'])
    parser.add_argument('--sf',type=Path,help='SpeechFake folder instead of MiniIMin')
    parser.add_argument('--out',type=Path,default=Path('runs/gain'))
    args = parser.parse_args()
    if args.task=='analyze':
        analyze(args.out)
    else:
        run(args)
