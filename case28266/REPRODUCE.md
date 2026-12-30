# How to reproduce the ItW-28266 case study

[Findings](README.md) · [Probe generator](../case_probes.py) · [Offline tests](../test_case.py) · [Earlier noise experiment](../noise30/README.md)

## Run from the repository root

Use the Linux CPU environment and the two downloads in the [30-seed setup instructions](../noise30/REPRODUCE.md#local-run). Only the initial installation and download block is needed. The reference checkout is [AntiDeepfake at 78d6c85](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c). Keep the sparse archive intact.

```bash
source ../AntiDeepfake/.venv-telephony/bin/activate
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=2
assets=../AntiDeepfake/telephony-assets
python -m unittest -v test_case
for model in aasist mms; do
    for mode in "" --levels --context; do
        python case_probes.py "$model" $mode --itw "$assets/index-128.zip" \
            --checkpoint "$assets/model.safetensors"
    done
done
python case_summary.py --itw "$assets/index-128.zip"
python level_summary.py --itw "$assets/index-128.zip"
python context_summary.py --itw "$assets/index-128.zip"
```

Each model runs in a separate Python process to keep the two repositories' model imports distinct. To parallelize, give the scorer disjoint half-open `--start` and `--stop` intervals. The main study covers seeds 0–59. The level study partitions 17 clips by index (0–16). The context study covers seeds 60–119. Use empty output directories when changing the partitions. Overlapping trial files cause validation to fail.

To redraw the figures from local results, run the following commands.

```bash
python -m pip install matplotlib==3.10.0
mkdir -p runs/figures
cp runs/case28266/results/conditions.csv runs/context28266/results/context.csv runs/figures/
python plot_case.py --itw "$assets/index-128.zip" --out runs/figures
```

## What each condition changes

The baseline is the first 32,000 samples of ItW-28266, a 47,376-sample 16 kHz mono file. Unless specified, the speech waveform stays fixed. The 10 dB noise is Gaussian, scaled by whole-excerpt mean square including the quiet start. The seed is the first 64 bits of the SHA-256 of the decimal seed, a colon and the recording ID. Each draw is shared across manipulations and detectors. AASIST uses upstream repeat/crop to 64,600 samples. MMS uses the available duration and layer-normalizes each input. Both use the [frozen pilot thresholds](../noise30/run.json).

| Condition | Construction |
|---|---|
| `clean`, `white10`, `white15`, `white20` | Original excerpt, then full-band noise at the stated SNR in dB. |
| `double_clean`, `double10` | Multiply the complete input by two (+6.02 dB). No clipping. |
| `low_native`, `high_native` | Split only the noise into complementary DFT bins below 4 kHz and at or above 4 kHz. Retain original component power. |
| `low10`, `high10` | Same components, each rescaled to 10 dB overall SNR. |
| `band_N`, `omit_N` | Keep only the noise band starting at N Hz, or remove it. The boundaries are 0, 1, 2, 4, 6 and 8 kHz, with Nyquist in the last band. Rescale the remaining noise to 10 dB in each case. Equal total power across different bandwidths gives different power per Hz. |
| `opening_only`, `rest_only` | Complementary masks on the noise, with a 10 ms cosine crossfade centered at 360 ms. Retain the original local noise amplitude. |
| `rest10` | Rescale noise outside the opening to restore 10 dB over the full two seconds. |
| `hp200_clean`, `hp200_same_noise`, `hp200_10` | Apply a fourth-order 200 Hz Butterworth high-pass filter forward and backward to the original. Test alone, with unchanged noise, and with noise rescaled to the filtered signal, respectively. |
| `reduced_noise` | Original excerpt plus exactly the lower noise amplitude used for `hp200_10`. |
| `shift_clean`, `shift10` | Window from 0.360 to 2.360 s with the original noise aligned to the source timeline. |
| `full_clean`, `full10` | Whole recording. Set noise power using the entire recording in `full10`. |

The three comparison fakes are the nearest same-speaker examples in six normalized log power bands (0, 300, 1,000, 2,000, 4,000, 6,000 and 8,000 Hz boundaries), by Euclidean distance. They receive five noisy conditions over seeds 0–29. The earlier pilot outcomes were known when designing this exploratory analysis.

## Measurements and validation

- **Acoustics.** RMS uses a full-scale reference of 1. The onset proxy is the first 20 ms frame whose RMS comes within 35 dB of the maximum, sampled every 10 ms. This rule does not identify phonetic boundaries. Power spectra use Welch averaging, 100 ms Hann windows, a 10 ms hop, 3,200-point transforms and no detrending. The centroid is weighted by power. [Band SNRs](band_snr.csv) compare the original and the added noise separately in each band.
- **Level study.** Each of the 17 clips uses its own original first two seconds or less. A single multiplier based on its clean RMS sets the clean source to −34.36 dBFS or −27.62 dBFS. Apply the same multiplier to its noisy mixtures. The target is already at the quiet level. These are diagnostic anchors chosen from the evaluation set.
- **Context study.** The first two seconds define the 10 dB noise amplitude. The true extension, the extension through 2.600 s and the noise-tail control use exactly the same initial float32 samples. The noise-tail control fades the source out over 10 ms immediately after 2.000 s, then keeps the added noise alone. The last two seconds and full recording with separately rescaled noise are additional checks. See [realized SNRs](context.csv).
- **Scoring.** A positive or zero margin (score minus frozen threshold) accepts the recording as genuine. Raw units differ between models. In [conditions.csv](conditions.csv), paired changes use the same seed's `white10` as reference, or `clean` for seed −1. In [context.csv](context.csv) the reference is `prefix10`. Seeds 0–29 and 30–59 appear separately and combined in the main target table. A clean observation is counted once.
- **Checks.** The summary scripts regenerate the float32 inputs and match their SHA-256 digests to both scoring jobs. They require complete, unique, finite scores. Replicated controls must preserve the old decisions and stay within 0.005 raw score units. A separate local run repeated all 26 noisy conditions at seed 30 for each detector.

## Execution records

The [main probe run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52749159177), [level follow-up](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52749591122) and [fixed-prefix follow-up](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52749971737) used standard CPU runners with three threads, AASIST batch size one and MMS batch size eight. The CSVs preserve all paired scores after the temporary job artifacts expire. No recordings, model weights or speaker names are included with the study. [Model and data credits](../pilot/REPRODUCE.md#sources)
