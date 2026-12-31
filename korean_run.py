"""Frozen Korean panel. Fetch only public, revision-pinned, digest-checked bytes."""
import argparse
import csv
import io
import json
import os
import platform
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
import soundfile as sf

from emime_channel_run import check_pilot
from emime_channels import CHANNELS, transmit
from emime_probes import N, MEDIAN, sha, write_csv, ROOT
from repeat_noise import PILOT, THRESHOLDS, setup_model, protocol

REV = 'ae7907d1d8924631af3133508699b236f379cda3'
REPO = 'MiniIMin/korean-antispoof-dataset'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'
API = f'https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true'
PROTOCOL_HASH = 'dc3cbbb4a4f7cd3d51e3814a7fd897e032e8268cff5e1cdfb96e8abb7b5db9af'
SOURCES_HASH = '9eba42d6c6c04322482c16f3fc2bf3139faff1ccce491561f58935b98da79a05'
CACHE = ROOT / 'telephony-assets' / 'korean'
RUN = ROOT / 'runs' / 'korean'
VOICES = ('BongJinNeural', 'GookMinNeural', 'InJoonNeural', 'JiMinNeural',
          'SeoHyeonNeural', 'SunHiNeural')
VIEWS = (*CHANNELS, 'level16', 'level_mu')
SHARDS = 16


def fetch(url, path, digest=None):
    if path.exists():
        data = path.read_bytes()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = subprocess.check_output([
            'curl', '--proto', '=https', '--proto-redir', '=https', '-fsSL',
            '--max-filesize', '5000000', '--max-time', '90', '--retry', '6',
            '--retry-all-errors', '--retry-max-time', '360', url])
    if digest and sha(data) != digest:
        raise ValueError('Source digest mismatch')
    if not path.exists():
        path.write_bytes(data)
    return data


def panel():
    listing = json.loads(fetch(API, CACHE / 'listing.json'))
    hashes = {f['rfilename']: f['lfs']['sha256'] for f in listing['siblings']
              if f['rfilename'].endswith(('.flac', '.wav'))}
    if listing['sha'] != REV or sha(json.dumps(hashes, sort_keys=True).encode()) != SOURCES_HASH:
        raise ValueError('Changed audio manifest')
    raw = fetch(BASE + 'eval_protocol.csv', CACHE / 'protocol.csv', PROTOCOL_HASH)
    seen, groups, sources = set(), {}, {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        rel = '/'.join(row['file_path'].split('/')[-3:])
        filename = Path(rel)
        spk, part, prompt = filename.stem.split('_')
        if part != '003' or not re.fullmatch(r'\d{3}_003_\d{4}', filename.stem):
            raise ValueError('Unexpected identifier')
        voice = row['voice']
        if voice == '-':
            expected = (f'test_data_01/{spk}/{filename.stem}.flac', 'bonafide', 'zeroth_korean')
            voice = 'genuine'
        elif voice in VOICES:
            expected = (f'tts_output/{voice}/{filename.stem}.wav', 'spoof', 'azure_tts')
            spk = ''
        else:
            raise ValueError('Unknown voice')
        if rel in seen or (rel, row['label'], row['source']) != expected:
            raise ValueError('Inconsistent label or repeated source path')
        seen.add(rel)
        h = hashes[rel]
        groups.setdefault(filename.stem, set()).add(voice)
        identity = dict(clip=h, speaker=spk, prompt=prompt, voice=voice)
        if h in sources and (voice == 'genuine' or identity != sources[h]['id']):
            raise ValueError('Contradictory duplicate')
        sources.setdefault(h, dict(id=identity, rel=rel))
    if seen != set(hashes) or len(groups) != 457 or any(
            g != {'genuine', *VOICES} for g in groups.values()):
        raise ValueError('Incomplete protocol')
    rows = [sources[h] for h in sorted(sources)]
    real = [r['id'] for r in rows if r['id']['speaker']]
    prompts = {r['prompt'] for r in real}
    fake = Counter((r['id']['prompt'], r['id']['voice']) for r in rows if not r['id']['speaker'])
    if (len(rows), len(real), len({r['speaker'] for r in real}), len(prompts)) != (2995, 457, 10, 423):
        raise ValueError('Unexpected panel size')
    if fake != Counter((p, v) for p in prompts for v in VOICES):
        raise ValueError('Expected one unique synthesis per prompt and voice')
    return rows


def materialize(row):
    return fetch(BASE + row['rel'], CACHE / row['id']['clip'], row['id']['clip'])


def decode(row):
    x, rate = sf.read(io.BytesIO(materialize(row)), dtype='float32')
    if rate != 16000 or x.ndim != 1:
        raise ValueError('Expected mono 16 kHz')
    return x


def render(x):
    x = np.asarray(x, dtype='<f4')
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError('Expected non-empty finite mono samples in [-1, 1]')
    start = max(0, (len(x) - N) // 2)
    y = np.resize(x, N) if len(x) < N else x[start:start+N]
    rms = np.sqrt(np.mean(y.astype('float64')**2))
    if not rms:
        raise ValueError('Silent window')
    peak = float(np.max(np.abs(y)))
    target = 10 ** (MEDIAN / 20) / rms
    gain = min(target, 1 / peak)
    matched = (y.astype('float64') * gain).astype('<f4')
    signals = [transmit(y, c) for c in CHANNELS]
    signals += [transmit(matched, c) for c in ('wide16', 'mulaw')]
    waves = np.stack([s.wave for s in signals])
    audit = dict(samples=len(x), wrapped=int(len(x) < N), rms_db=20*np.log10(rms),
                 peak=peak, limited=int(gain < target), gain=gain,
                 pcm_sat=signals[3].pcm_saturated, level_sat=signals[-1].pcm_saturated,
                 window=sha(y.tobytes()), inputs=sha(waves.tobytes()))
    return waves, audit


def score(model, rows, reader, out, threads=3):
    args = SimpleNamespace(pilot_repo=ROOT.parent/'AntiDeepfake', model=model,
                           threads=threads, batch_size=1 if model == 'aasist' else 8,
                           checkpoint=ROOT.parent/'model.safetensors')
    check_pilot(args.pilot_repo)
    if model == 'aasist':
        import aasist_adapter  # noqa: F401 local models first
    protocol(args.pilot_repo)
    scorer = setup_model(args)
    import torch
    results = []
    for i, row in enumerate(rows, 1):
        waves, audit = render(reader(row))
        z = scorer(waves)
        if z.shape != (len(VIEWS),) or not np.isfinite(z).all():
            raise ValueError('Nonfinite or missing model output')
        results.append(dict(**row['id'], **audit, **dict(zip(VIEWS, map(float, z)))))
        if i % 25 == 0 or i == len(rows):
            print(model, i, '/', len(rows), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, results)
    meta = dict(model=model, threshold=THRESHOLDS[model], items=len(rows),
                commit=os.getenv('GITHUB_SHA'), pilot=PILOT['pilot_commit'],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                soundfile=sf.__version__, torch=torch.__version__, batch=args.batch_size,
                threads=threads, sha256=sha(out.read_bytes()))
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=('fetch', 'audit', *THRESHOLDS))
    ap.add_argument('--shard', type=int, choices=range(SHARDS), required=True)
    args = ap.parse_args()
    rows = panel()[args.shard::SHARDS]
    if args.task == 'fetch':
        with ThreadPoolExecutor(2) as pool:
            for _ in pool.map(materialize, rows):
                pass
    elif args.task == 'audit':
        for r in rows:
            render(decode(r))
    else:
        score(args.task, rows, decode, RUN/args.task/f'{args.shard:02}.csv')
    print(args.task, 'verified', len(rows), 'recordings')


if __name__ == '__main__':
    main()
