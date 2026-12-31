# Reproduce the Korean evaluations

[Study](README.md) · [Design](DESIGN.md) · [Pre-score commit](https://github.com/geronimo03/telephony-spoof-eval/commit/88772ddd7d458613d684596963fd08e5e309e8b8) · [Primary run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52919669977) · [Workflow](../.github/workflows/korean.yml)

All commands run from the repository root on this branch, `experiment/korean-antispoof`. Use a clean Linux x86-64 environment with Python 3.10, venv, curl, Git and tar. Code and aggregate results are included. Raw media, transcripts and per-recording scores are excluded from Git. Check [source terms](#sources) before downloading. GitHub Actions ran the matched panel in 16 shards, with one short-lived score artifact per model per shard. SpeechFake ran separately on CPU with the same inference environment. No user audio or API keys are needed.

## Offline checks and figures

Use the package versions below or the pinned inference environment. The first command needs only the Python standard library. It checks the published counts, rates and transitions. Unit tests use generated signals and logits. Figures read the aggregate CSVs and need no media, models or network.

```bash
python korean/check_tables.py
python -m pip install numpy==1.26.4 scipy==1.13.1 soundfile==0.13.1 matplotlib==3.10.0
python -m unittest test_korean_run test_korean_metrics test_fetch_speechfake test_emime_channels test_emime_g711
python plot_korean.py
```

## Get the public audio and verify preprocessing

The fetch stage verifies source manifests. MiniIMin uses a pinned revision, protocol checksum and a hash of the complete path-to-digest map. SpeechFake checks the official archive directories, metadata, individual CRCs, ordered selection and ordered SHA-256 digests. Its downloader uses HTTP Range. If the server ignores the range or the release changes, acquisition fails. A full SpeechFake download is unnecessary.

```bash
export SF_DIR="$PWD/../private-speechfake"
python fetch_speechfake.py "$SF_DIR"
python korean_speechfake.py "$SF_DIR" audit
for shard in {0..15}; do
    python korean_run.py fetch --shard "$shard" || exit 1
    python korean_run.py audit --shard "$shard" || exit 1
done
```

## Repeat inference and aggregation

Use a fresh sibling checkout for the pinned MMS implementation. Both checkpoints are verified by the [AASIST adapter](../aasist_adapter.py) and the [MMS loader](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/extract.py). The full run takes substantial CPU time. Separate Python processes avoid collisions between the two repositories' model packages.

```bash
set -e
git clone --no-checkout https://github.com/geronimo03/AntiDeepfake.git ../AntiDeepfake
git -C ../AntiDeepfake checkout --detach 78d6c85c860b9d11892ac99360db53f4662a6e1c
bash ../AntiDeepfake/experiments/telephony/setup_cpu.sh
source ../AntiDeepfake/.venv-telephony/bin/activate
curl -fsSL --retry 5 --max-filesize 1269622944 -o ../model.safetensors \
  https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/resolve/7928e119e09f616b2ce698892e00ca22dbaa40bf/model.safetensors

export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=2
export SF_DIR="$PWD/../private-speechfake"
for model in aasist mms; do
    python korean_speechfake.py "$SF_DIR" "$model"
    for shard in {0..15}; do
        python korean_run.py "$model" --shard "$shard"
    done
done
python korean_summary.py "$SF_DIR" --out runs/korean/results
python plot_korean.py --folder runs/korean/results
```

The 16 shards are disjoint slices of sorted unique audio hashes. They can run independently. Place the CSV and JSON pair from each shard in `runs/korean/{aasist,mms}/`. The local runner already writes there. Aggregation reads the manifests and score files without loading either model. It verifies source identities, exact grid coverage, finite outputs, pilot revision, thresholds, score-file hashes and byte-identical input stacks across detectors. Different CPU implementations may change the last digits of logits and affect near-threshold decisions. Provenance records the originating workflow commit when available. Blank commit fields identify the separate local SpeechFake run.

## Table guide

| File | Unit and interpretation |
| --- | --- |
| [overall.csv](overall.csv) | One model and view. False alarm, miss and matched rank percentages with raw denominators. |
| [contrasts.csv](contrasts.csv) | View minus baseline in percentage points. Up and down count individual increases and decreases, including half changes for rank. Lo and hi give percentile interval limits. |
| [speakers.csv](speakers.csv) · [voices.csv](voices.csv) | Genuine speaker or synthetic voice breakdown within MiniIMin. Speaker labels are source prefixes. |
| [speechfake.csv](speechfake.csv) · [systems.csv](systems.csv) | Pilot totals and per-system misses. Every AUROC uses the same 100 genuine clips. |
| [speechfake_changes.csv](speechfake_changes.csv) | Counts of new and resolved errors for the same SpeechFake clips. |
| [audit.csv](audit.csv) · [level_check.csv](level_check.csv) | Input diagnostics and post hoc ordering using only negative RMS in dBFS. Saturation counts are samples on the shared PCM path, counted once per window. |
| [provenance.csv](provenance.csv) | Scoring environment, decision threshold and SHA-256 of each transient score file. |

All rates and AUROCs are on a 0–100 scale. A positive error change is worse. A positive ranking change is better. The two ranking definitions have different denominators.

## Sources

* [MiniIMin Korean anti-spoof dataset](https://huggingface.co/datasets/MiniIMin/korean-antispoof-dataset/tree/ae7907d1d8924631af3133508699b236f379cda3) with Zeroth-Korean and Azure TTS labels. No license was displayed on the dataset page at inspection.
* [SpeechFake](https://github.com/YMLLG/SPEECHFAKE), [ModelScope release](https://www.modelscope.cn/datasets/inclusionAI/SPEECHFAKE) and [upstream terms](https://www.modelscope.cn/datasets/inclusionAI/SPEECHFAKE/resolve/master/LICENSE.txt). Credit to the dataset creators and original contributors. See the terms for third-party components. This experiment selects and transforms audio locally and publishes measurements.
* [NAVER AASIST](https://github.com/clovaai/aasist) and [NII MMS-300M anti-deepfake](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/tree/7928e119e09f616b2ce698892e00ca22dbaa40bf). [Earlier threshold protocol](../pilot/README.md).
