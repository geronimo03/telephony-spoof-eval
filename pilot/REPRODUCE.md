# Reproduce AASIST on the In-the-Wild pilot

[Results](README.md) · [Adapter](../aasist_adapter.py) · [Experiment](../evaluate_itw.py) · [Comparison](../compare_mms.py)

The experiment uses the full AASIST checkpoint already included in this fork. It runs inference on CPU. No training, MMS checkpoint or ASVspoof download is required.

## Set up

Use Linux x86-64, Python 3.10, Git, curl and a filesystem that supports sparse files. Start in this repository's root. The original AASIST training environment is separate.

```bash
python3.10 -m venv .venv-itw
source .venv-itw/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-itw.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python -m unittest -v test_itw
```

Use the matching [AntiDeepfake revision](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony) for the simulator, protocol, metrics and frozen MMS results. If that revision is already available at `../AntiDeepfake`, skip this clone. For another location, pass `--pilot-repo PATH` to both evaluation and comparison commands.

```bash
git clone --no-checkout https://github.com/geronimo03/AntiDeepfake.git ../AntiDeepfake
git -C ../AntiDeepfake checkout --detach 78d6c85c860b9d11892ac99360db53f4662a6e1c
```

## Run

```bash
python fetch_itw.py
python evaluate_itw.py --out runs/aasist
python compare_mms.py --run runs/aasist
```

- [fetch_itw.py](../fetch_itw.py) verifies three SHA-256 byte ranges covering 128 WAV files, the metadata and the central directory in the [pinned release](https://huggingface.co/datasets/mueller91/In-The-Wild/tree/848bdd3a2b6e254ff79ab774c867f202cc6a318f). The sparse ZIP occupies about 40 MB and has an apparent size of 8.16 GB. Do not extract the entire file.
- If you already have the original pilot archive, skip the download and pass `--itw ../AntiDeepfake/telephony-assets/index-128.zip` to `evaluate_itw.py`. The complete ZIP from the same revision also works.
- Use a new output directory for each run. Local manifests contain speaker names. Keep `runs/` and `telephony-assets/` out of version control.
- Compare your `runs/aasist/run.json` against [run.json](run.json). The protocol hash covers ordered trial records including speakers, split membership, labels and WAV CRCs. The two audio hashes cover little-endian float32 samples in manifest and condition order before model-specific padding. Different CPU kernels can introduce small score differences.

## How the adapter works

1. The [source protocol](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/generate_protocols.py) takes up to the first 32,000 samples at 16 kHz. It scales peaks above one once, then generates each simulated channel from the same source. Noise is seeded per recording. The 8 kHz conditions return to 16 kHz before noise is added.
2. [AASISTScorer.score](../aasist_adapter.py) accepts a float array shaped `[batch, samples]`. It uses [the upstream evaluation padding](../data_utils.py) to repeat or crop each completed view to 64,600 samples. Repetition adds no new speech. The model runs with evaluation mode and gradient tracking disabled.
3. [AASIST's evaluation loop](../main.py#L291-L319) uses the raw bona fide logit in column 1. Higher values favor genuine speech. In the local CSV, `BonaFideLogit` stores this value. The `Score` pair `[0, value]` lets the shared evaluator recover it by subtraction. These two entries are a transport format for one score.
4. The [shared evaluator](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/evaluate_robustness.py) picks the attainable point nearest equal error on clean development scores, preferring fewer false alarms on ties. The cut is written to `threshold.json` before test scoring. A score at or above it is accepted as genuine. EER and ROC-AUC summarize the ranking across thresholds.
5. [compare_mms.py](../compare_mms.py) reads the literal CSV in the original notebook without executing it. It matches the 27 fake IDs under the six conditions with individual MMS scores. The original pilot published only aggregate results for the two G.711 conditions and for genuine clips.

## Sources

- [NAVER AASIST](https://github.com/clovaai/aasist), [paper](https://arxiv.org/abs/2110.01200), [license](../LICENSE) and [notice](../NOTICE). The model, weights and original training code are unchanged.
- Müller et al., [Does Audio Deepfake Detection Generalize?](https://arxiv.org/abs/2203.16263) and [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild).
- [Frozen MMS-300M report and provenance](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/pilot) and [missed-deepfakes notebook](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/Missed-deepfakes-lab.ipynb).
