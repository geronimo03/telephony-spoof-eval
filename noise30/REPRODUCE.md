# Reproduce the 30-seed experiment

[Results](README.md) · [Inference](../repeat_noise.py) · [Analysis](../summarize_noise.py) · [Tests](../test_noise.py)

## Local run

Use a fresh Linux x86-64 workspace with Python 3.10, venv, curl, Git, tar and a filesystem supporting sparse files. These commands start in the root of this repository. The sibling [AntiDeepfake checkout](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony) provides the simulator, MMS model, data downloader and reference metrics. If you already have that revision with its environment and assets, skip the setup block.

```bash
git clone --no-checkout https://github.com/geronimo03/AntiDeepfake.git ../AntiDeepfake
git -C ../AntiDeepfake checkout --detach 78d6c85c860b9d11892ac99360db53f4662a6e1c
bash ../AntiDeepfake/experiments/telephony/setup_cpu.sh
bash ../AntiDeepfake/experiments/telephony/fetch_pilot.sh
```

The downloader checks the NII checkpoint and byte ranges of the original In-the-Wild archive. Keep the sparse archive intact. Only the first 128 WAVs, the metadata and the central directory are available.

```bash
source ../AntiDeepfake/.venv-telephony/bin/activate
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=2
assets=../AntiDeepfake/telephony-assets
python -m unittest -v test_noise
python repeat_noise.py aasist --threads 3 --itw "$assets/index-128.zip"
python repeat_noise.py mms --threads 3 --itw "$assets/index-128.zip" \
  --checkpoint "$assets/model.safetensors"
python summarize_noise.py --itw "$assets/index-128.zip"
```

Each inference command writes a numeric cache per recording to `runs/noise30/<model>/`. The two models run in separate processes because both repositories have a Python package called `models`. For a short smoke test, append `--stop 1` to both inference commands. Drop that flag to resume. Use a new output directory if changing the model or code. For parallel runs, use disjoint zero-based intervals with `--start` inclusive and `--stop` exclusive. For a custom directory, use `--out PATH` for both detectors and `--run PATH` for the summary.

## What stays fixed

- Retrieve the exact 72 test IDs by applying the pilot's speaker split to the full roster with seed 1234, then selecting the first 128 WAVs in archive order. Check the SHA-256 of the complete ordered protocol. Use only the test rows.
- Use the original first two seconds or less, 16 kHz mono, with the same peak handling. Generate the original eight conditions once for replication. Exclude those control scores from the 30 fresh draws.
- Feed AASIST the transformed waveform after the upstream repeat/crop to 64,600 samples. Use the raw bona fide logit. Feed MMS the original-length transformed waveform with per-view layer normalization, then subtract the fake logit from the genuine logit in float64.
- Use each model's existing clean-development threshold for all 30 draws. Accept a clip as genuine at or above its threshold. No retraining or threshold selection uses these test scores.

## What varies

For noise seeds 0 through 29, the [original generator](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/generate_protocols.py) hashes the seed and recording ID to derive one waveform of Gaussian noise per pair. Scale the same noise to 20 and 10 dB using whole-excerpt power, including pauses. For the bandwidth control, resample 16 → 8 → 16 kHz before adding noise. Both models receive the same float32 inputs before their own preprocessing. No G.711 codec is applied in the four noisy conditions.

## Checks and outputs

The summary rebuilds all inputs, checks their digests against each detector, verifies the seed-1234 control metrics against both published pilots and checks the identities of the original MMS misses. A missing trial or a mismatch stops aggregation. Small numerical differences between CPU implementations can affect nearly tied scores. Investigate a failed check before interpreting a new run.

Results go to `runs/noise30/results/`. In [run.json](run.json), the input hashes use little-endian float32 in test manifest order. The fresh hash iterates seeds 0–29 within each clip, then conditions in the listed order. Compare this hash, the control hash and each checkpoint hash before comparing scores.

The [original model and data credits](../pilot/REPRODUCE.md#sources) apply. See also [NII's checkpoint terms](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/LICENSE-CHECKPOINT). No audio, weights, speaker names or embeddings are included in the results.

## Recreate the figure

```bash
python plot_noise_cases.py runs/noise30/results
```

The figure uses the four cases selected by the earlier MMS experiment and the paired 10 dB scores. To render it directly from the published CSVs, use `python plot_noise_cases.py noise30`.

## Execution record

The [GitHub Actions run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52745419585) used [this workflow](https://github.com/geronimo03/telephony-spoof-eval/blob/ecfb89ec21f792225b4bf290d14d28108cddf575/.github/workflows/noise30.yml) for eight disjoint groups of nine test clips. Each worker ran both models on CPU with three threads, a batch size of one for AASIST and eight for MMS. The run used Python 3.10.22, PyTorch 2.6.0+cpu, Fairseq 0.12.2, NumPy 1.26.4, SciPy 1.13.1 and SoundFile 0.13.1. The temporary job archives expire. The CSVs in this directory preserve the numeric results.
