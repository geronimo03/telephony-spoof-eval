"""Rebuild the detector-blind EMIME sample from the pinned RVCBench metadata."""
from collections import defaultdict
from io import BytesIO

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from emime_probes import M, N, SYSTEMS, OUT, fetch, decode, probes, sha, rms, write_csv

METADATA = "3951f5b48919f68d2779f76d89bb53c6a9e7ab89969fe82702affe115efe7f8b"


def candidates():
    meta = fetch("metadata.parquet", METADATA)
    rows = pq.read_table(BytesIO(meta), filters=[("condition", "=", "cross-lingual")])
    pairs = defaultdict(dict)
    for r in rows.to_pylist():
        if r["model"] not in SYSTEMS[1:]:
            continue
        group = pairs[r["pair_id"]]
        if r["source_dataset"] != "Bilingual_uedin" or r["model"] in group:
            raise ValueError("Unexpected source or repeated system")
        group[r["model"]] = r
    eligible = defaultdict(lambda: defaultdict(list))
    for pair, group in sorted(pairs.items()):
        if len(group) != 4 or min(r["duration_sec"] for r in group.values()) < M/16000:
            continue
        for key in ("speaker_id", "language", "prompt_language", "prompt_utterance",
                    "target_utterance", "text", "ground_truth_file_name"):
            if len({r[key] for r in group.values()}) != 1:
                raise ValueError(f"Inconsistent {key} for {pair}")
        r = group[SYSTEMS[1]]
        speaker = r["speaker_id"]
        if ({r["language"], r["prompt_language"]} != {"en", "zh"} or
                not all(r[k].startswith(speaker + "_") for k in ("target_utterance", "prompt_utterance")) or
                r["ground_truth_file_name"] != f'ground_truth/Bilingual_uedin/{r["target_utterance"]}.wav'):
            raise ValueError(f"Invalid cross-lingual pair {pair}")
        eligible[speaker][r["language"]].append(group)
    return eligible


def block(group):
    ref = group[SYSTEMS[1]]
    pair = ref["pair_id"]
    records = []
    for i, system in enumerate(SYSTEMS):
        name = group[system]["file_name"] if i else ref["ground_truth_file_name"]
        data = fetch(name, group[system]["sha256"] if i else None)
        if sf.info(BytesIO(data)).duration < M/16000:
            return []
        x = decode(data, system)
        if rms(x[:N]) <= 1e-5:
            return []
        try:
            waves = list(probes(x, pair))
        except ValueError as exc:
            if str(exc) != "Invalid probe":
                raise
            print("Skipping out-of-range block", pair, system, flush=True)
            return []
        gain = next(g for (s, level, end), y, g in waves if level == "reference")
        records.append(dict(clip=f"{pair.split('-')[-1]}-{i}", speaker=ref["speaker_id"],
                            pair=pair, language=ref["language"], system=system,
                            source_dbfs=round(20*np.log10(rms(x[:N])), 5),
                            tail_dbfs=round(20*np.log10(max(1e-12, rms(x[N:]))), 5),
                            reference_gain=round(gain, 8), file=name, sha256=sha(data)))
    return records


def select():
    rows = []
    for speaker, groups in sorted(candidates().items()):
        selected = []
        for lang, quota in [("en", 2), ("zh", 1)]:
            count = 0
            for group in groups[lang]:
                if count >= quota:
                    break
                accepted = block(group)
                if accepted:
                    selected.extend(accepted)
                    count += 1
        print(speaker, len(selected)//len(SYSTEMS), flush=True)
        rows.extend(selected)
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated file")
    write_csv(OUT / "manifest.csv", rows)


if __name__ == "__main__":
    select()
