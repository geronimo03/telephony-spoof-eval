# Reproduce the external-speaker replication

[Findings](README.md) · [Design](DESIGN.md) · [Scoring commit](https://github.com/geronimo03/telephony-spoof-eval/commit/9b5c25ac454ce791a16e7d5e8ebbadd7d6a96805) · [Workflow](https://github.com/geronimo03/telephony-spoof-eval/blob/f91fe5137bd9efb348078ffcf435201de2dff8bd/.github/workflows/emime.yml) · [Run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52753359268)

## Analyze the published scores offline

From the root of this repository, use Python 3.10 with NumPy 1.26.4, SciPy 1.13.1, SoundFile 0.13.1 and Matplotlib 3.10.0. These commands require no source speech or weights.

```bash
python -m unittest -v test_emime
python emime_summary.py
python plot_emime.py
```

## Repeat the inference

Use a clean Linux x86-64 checkout with Python 3.10, venv, curl, Git and tar. The sibling checkout provides the CPU environment and NII model implementation. To reuse an existing environment, check its revision first. The scripts verify both checkpoints by SHA-256. If you have a local MMS checkpoint, pass its location with `--checkpoint` instead of downloading it again.

```bash
git clone --no-checkout https://github.com/geronimo03/AntiDeepfake.git ../AntiDeepfake
git -C ../AntiDeepfake checkout --detach 78d6c85c860b9d11892ac99360db53f4662a6e1c
bash ../AntiDeepfake/experiments/telephony/setup_cpu.sh
source ../AntiDeepfake/.venv-telephony/bin/activate
curl -fsSL --retry 4 --max-filesize 1269622944 -o ../model.safetensors \
  https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/resolve/7928e119e09f616b2ce698892e00ca22dbaa40bf/model.safetensors

export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=2
for speaker in MF1 MF3 MF4 MF5 MF6 MF7 MM1 MM2 MM3 MM4 MM5 MM6 MM7; do
    for model in aasist mms; do
        python emime_probes.py "$model" "$speaker"
    done
done
python emime_summary.py --assemble runs/emime
python plot_emime.py
```

Each speaker can run independently. Use separate Python processes to avoid collisions between the two repositories' model packages. Media stay in the ignored `telephony-assets/emime` directory. The raw files in `runs/emime` contain one input hash per score. Assembly recomputes every waveform, checks both model files against its SHA-256 and rejects missing, repeated, nonfinite or unexpected trials. The checked-in [input digests](inputs.csv) hash each clip's concatenated 32-byte view hashes in [generator order](../emime_probes.py). To verify source bytes, input hashes, prefix identity, doubling and SNR without running either model, use `python emime_summary.py --check-audio`. This downloads the media if absent. Floating-point differences across CPU kernels may affect scores close to a threshold.

## Sample selection

The [RVCBench release](https://huggingface.co/datasets/Nanboy/RVCBench-Cloned-Speech/tree/365897b08925e241672731f25bcb5edc5857417f) supplies existing cross-lingual clones and their **target** recordings from [EMIME](https://arxiv.org/html/2602.00443v1#A2). The prompt recording is in the other language. Speaker IDs denote intended identities. No independent speaker verification or transcription check was performed. Use the source's noncommercial research terms and the licenses of the recordings, systems and checkpoints. This repository distributes derived measurements and code only.

[Selection code](../emime_select.py) groups metadata by pair ID and checks the speaker, target, prompt, language and requested text across all four systems. All synthetic sources are 24 kHz. Genuine sources are 96 kHz. This difference can confound absolute class comparisons. The pinned metadata contains 200 cross-lingual targets. We required a complete group of five WAVs, each at least 2.961 s long, usable prefix energy and all probe peaks at or below full scale. We considered pair IDs in ascending order within speaker and language, taking up to two English and one Mandarin target. One candidate group failed the peak check. MM4 and MM7 had no eligible Mandarin target. These duration and headroom filters limit the population to which the results apply.

To rebuild the manifest from the pinned metadata, run the following in the reference environment. The scoring loop itself only needs the published manifest. File hashes are recorded for all 185 unique source WAVs.

```bash
python -m pip install --no-deps pyarrow==18.1.0
python emime_select.py
git diff --exit-code -- emime/manifest.csv
```

## Signals and thresholds

- Decode the full mono file in float64, resample with SciPy's default polyphase filter to 16 kHz and keep the first 47,376 samples. No VAD, alignment, onset trimming or telephone codec is applied.
- Seed −1 means clean. For seeds 0–4, seed NumPy's default generator with the first 64 bits of SHA-256 of `emime:{pair}:{seed}` as a big-endian integer. Share the standard normal vector across the five recordings of each target. Scale it separately per recording for a 10 dB SNR on the first 32,000 samples. Keep that scale for the extension.
- Set the clean prefix RMS to the [case study](../case28266/README.md) levels −34.363493 and −27.619514 dBFS. Apply one gain to source plus noise. Exact doubling of the quiet prefix is a separate +6.0206 dB test. The reference preserves the resampled source level on 181 clips. Four require one common attenuation factor across all reference views to keep peaks within range.
- The continued and faded versions preserve the same float32 prefix. The latter fades the source to zero over 160 samples after the prefix. It retains the noise when present. Across 925 noisy recordings and draws the full-window SNR ranges from 8.53 to 14.70 dB for continuation and 8.25 to 8.56 dB for fading. Clean faded trials end in silence.
- [AASIST](../aasist_adapter.py) repeats or crops **after** intervention to 64,600 samples and reports the raw bona fide logit. [MMS-300M](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/extract.py) applies waveform layer normalization separately to each view. Its score is the real logit minus the fake logit. Batch sizes are 1 and 8, respectively. Only equal-length views share a batch.
- Predict genuine for scores at or above −1.754345178604126 (AASIST) or 0.9366294275969267 (MMS). Both thresholds come from the original clean In-the-Wild development set. No EMIME recalibration was performed.

## Checks on this run

The 185 SHA-256 file hashes have no overlap with those of the original 128 In-the-Wild files. The 37 targets cover 25 distinct requested text strings. Some speakers therefore share text. A separate two-thread CPU rerun covered the first genuine source and first CosyVoice 2 clone in the manifest, with 60 views each per detector. The largest absolute differences from the three-thread workflow were 0.0000011 or less for AASIST and 0.000206 or less for MMS. All 240 decisions agreed.

## Reading the outputs

[Scores](scores/) identify the source via [manifest.csv](manifest.csv). A trial key is the tuple of clip, seed, level and ending. A positive change in **error** is worse for either class. A positive change in **score** means a shift toward genuine for either class. Compare scores only within one detector.

| Output | Interpretation |
|---|---|
| [rates.csv](rates.csv) | Raw counts and percentages, plus equal-speaker error rates across all ten views per noise setting |
| [comparisons.csv](comparisons.csv) | Paired before and after rates, changes in percentage points, raw counts of new and corrected errors, gross flips and score changes |
| [by_speaker.csv](by_speaker.csv) | Primary changes within each speaker, for genuine, all clones and each system |
| [by_language.csv](by_language.csv) | Same noisy contrasts split by target language. All speakers have two English targets. Eleven have one Mandarin target |
| [matched_ranking.csv](matched_ranking.csv) | Secondary check of how often a genuine target outranks its matched clone on the same seed, counting ties as half. This is a within-target comparison, distinct from a corpus-wide AUC |

For each contrast take paired differences on the same recording and draw. Average within speaker, then equally over speakers. The complete matched groups weight the four systems equally within the clone aggregate. Count genuine files once per condition. Raw counts give slightly more weight to the eleven speakers with three targets. Gross flip rates include changes in both directions. A net change of zero can hide offsetting corrections and new errors.

Percentile intervals use 10,000 resamples of the observed speakers with replacement (NumPy seed 28266), preserving all conditions of each sampled speaker. Repeated draws measure noise variation within recordings. They do not provide more independent speakers. These descriptive intervals condition on this corpus, its texts and the chosen systems. They have no multiple-comparison adjustment. A zero-width interval for an unobserved event does not bound its population frequency.
