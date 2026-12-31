"""Score only the locked SpeechFake pilot. All selected audio is mono 16 kHz."""
import argparse
import io
from pathlib import Path

import soundfile as sf

from emime_probes import read_csv, sha
from korean_run import RUN, THRESHOLDS, render, score

PATH_HASH = '3d42f5f28ca13df77737ad201d8e67f2121b5f52a67e9bb33104292b866ada6f'
AUDIO_HASH = 'daccee81d194a73c7fa5bd0725229a0cd79ce9e0408571256b4b3df319396368'
SYSTEMS = ('CommonVoice', 'CosyVoice', 'EdgeTTS', 'MeloTTS', 'OpenVoice', 'SeedVC')


def panel(folder):
    rows = read_csv(folder / 'manifest.csv')
    for field, expected in [('path', PATH_HASH), ('sha256', AUDIO_HASH)]:
        if sha(''.join(r[field] + '\n' for r in rows).encode()) != expected:
            raise ValueError('Wrong SpeechFake sample or byte digest')
    result = []
    for i, r in enumerate(rows):
        group = SYSTEMS[0 if i < 100 else 1+(i-100)//20]
        expected = ('bonafide', '-') if i < 100 else ('spoof', 'TTS' if i < 160 else 'VC')
        if (r['language'], r['model'], r['label'], r['generator']) != ('ko', group, *expected):
            raise ValueError('Inconsistent test_ko label')
        result.append(dict(id=dict(clip=r['sha256'], system=group), path=folder/r['path']))
    return result


def decode(row):
    data = row['path'].read_bytes()
    if sha(data) != row['id']['clip']:
        raise ValueError('Changed file')
    x, rate = sf.read(io.BytesIO(data), dtype='float32')
    if rate != 16000 or x.ndim != 1:
        raise ValueError('Expected mono 16 kHz')
    return x


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('task', choices=('audit', *THRESHOLDS))
    args = parser.parse_args()
    items = panel(args.folder)
    if args.task == 'audit':
        audits = [render(decode(row))[1] for row in items]
        print('Distinct center windows:', len({r['window'] for r in audits}))
        print('Wrapped:', sum(r['wrapped'] for r in audits))
    else:
        score(args.task, items, decode, RUN/args.task/'speechfake.csv')
