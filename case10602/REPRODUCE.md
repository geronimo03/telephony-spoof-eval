# Reproduce the ItW-10602 study

[Findings](README.md) · [Threshold search](../and_influence.py) · [Signal changes](../probe_10602.py) · [Aggregation](../summarize_10602.py) · [Figure](../plot_10602.py)

Run from the repository root. The reference [noise30 data](../noise30/README.md) were read from [5a9e5b0](https://github.com/geronimo03/telephony-spoof-eval/tree/5a9e5b059f17bc3032efe5bc7e1c2049f2608445/noise30). Generated files go under the ignored `runs/case10602/` directory. The reported tables are in `case10602/`.

## Replay from the published scores

Python 3.10 and NumPy suffice for the threshold analysis. For the remaining steps, the reference environment used NumPy 1.26.4, SciPy 1.13.1, SoundFile 0.13.1 and Matplotlib 3.10.0. No model download is needed for this replay.

```bash
python and_influence.py
python -m unittest -v test_and_influence
python summarize_10602.py --published
python plot_10602.py
python -m unittest -v test_probe_10602
```

The first command joins [raw scores](../noise30/scores_snr10.csv) by recording and seed with [control labels](../noise30/controls.csv). Each ID must have exactly one pair of logits or margins for each seed from 0 to 29. Seed 1234 contributes no trial. A positive decision flags a fake. Each comparison is strict, so a score equal to the cutoff counts as genuine.

For a cap of k false positives, sort genuine MMS scores and take the (k + 1)th as the standalone cutoff. For AND, try every distinct genuine AASIST score and positive infinity as a cutoff. Among trials below each AASIST cutoff, repeat the MMS calculation. Use infinity when all remaining genuine trials fit. Raising either cutoff to the next genuine score cannot add false positives under strict inequality. It can add true positives. This searches the attainable maximum, including ties. Equal TP counts favor the least restrictive AASIST cutoff. With infinity, the rule reduces to MMS.

The [operating points](operating_points.csv) distinguish three procedures.

- **Clean development** uses [the original thresholds](../noise30/run.json) with no search.
- **Frozen full fit** reapplies the two rules fitted to the full test sample. Deleting a genuine recording changes only false positives and their denominator.
- **Refit** maximizes TP on the remaining sample, holding the FP count cap at 64 or using `floor(64 × remaining genuine trials / 1350)`. Empty cap cells indicate evaluation without a new search. The two partial deletions use membership in the full fit's veto set, chosen after observing the results.

The full comparison includes [each genuine deletion](deletions.csv), [caps 55 to 70](cap_sensitivity.csv) and [counts by recording](by_recording.csv). The cap sweep uses absolute counts on each dataset. A flag is a TP for a fake or an FP for a genuine trial. A veto is a flag from the relaxed MMS gate that the AASIST gate removes. Gains and losses compare the final AND rule with **standalone** MMS at the same cap.

## Recompute measurements and model outputs

Use the setup block in [noise30's local instructions](../noise30/REPRODUCE.md#local-run), including the pinned [AntiDeepfake simulator and model code](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c). Keep the verified sparse ZIP intact. The [pilot credits](../pilot/REPRODUCE.md#sources) and [checkpoint terms](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/LICENSE-CHECKPOINT) apply. Keep the audio and weights outside Git.

```bash
source ../AntiDeepfake/.venv-telephony/bin/activate
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=-1 MALLOC_ARENA_MAX=2
assets=../AntiDeepfake/telephony-assets
python and_influence.py
python probe_10602.py measure --itw "$assets/index-128.zip"
for model in aasist mms; do
    python probe_10602.py "$model" --itw "$assets/index-128.zip" --checkpoint "$assets/model.safetensors"
    python probe_10602.py "$model" --followup --itw "$assets/index-128.zip" --checkpoint "$assets/model.safetensors"
done
python summarize_10602.py
python plot_10602.py --src runs/case10602
```

The CPU run used Python 3.10.22, PyTorch 2.6.0+cpu and Fairseq 0.12.2. Each model runs in its own process to avoid a package name collision. The [existing adapters](../repeat_noise.py) check the checkpoints, repeat or crop to 64,600 samples for AASIST (batch 1), and apply per-input layer normalization before MMS (batch 8). We use the raw AASIST bona fide logit and MMS genuine-minus-fake margin. Larger scores favor genuine speech.

### What the probes change

Take up to 32,000 samples at 16 kHz, matching the pilot peak handling and protocol hash. The target is long enough for all windows. Gaussian noise uses the first 64 bits of SHA-256 of the decimal seed, a colon and the ID. Scale it to 10 dB SNR over the original two seconds. All source edits restore the original **source** RMS before adding the unchanged noise vector. The gain probe instead scales the entire mixture, preserving SNR. Timing of the added noise is fixed relative to the two-second window.

| Condition | Signal operation |
|---|---|
| `original` | Use the first two seconds plus noise. Verify equality with the simulator's float32 view. |
| `double` | Multiply that entire noisy input by two (+6.02 dB). Reject any peak reaching full scale. |
| `band8_matched` | Resample the source 16 → 8 → 16 kHz with SciPy polyphase filters. Restore RMS before mixing. The earlier noise30 bandwidth test also rescaled the noise. |
| `mute_start` | Suppress the source over the opening 900 ms, fading in over its final 10 ms. |
| `shift_window` | Use 0.9–2.9 s from the same recording. Both content and boundaries change. |
| `stop_2_4k` | Apply a 2–4 kHz Butterworth bandstop, SciPy order parameter 4, forward and backward. The filter has transition bands. |
| `fade_end` | Fade the source to zero over the last 10 ms. |
| `mute_end` | Fade down from 1.890 to 1.900 s, then remove the final 100 ms of source. Restoring overall source RMS raises the retained signal by about 2.85 dB. |

Fades use half-cosines. The main run scores the first seven rows for seeds 0–29. The follow-up adds the last row on these seeds and tests original, double and mute_end on seeds 30–59. There are 330 matched inputs and 660 scores. [Joined probes](probes.csv) include SHA-256 hashes of the little-endian float32 waveforms before model-specific preprocessing. The join rejects mismatched hashes, missing pairs and duplicate scores.

### Reading the outputs

- [Genuine recordings](genuine.csv) contain measurements on the original excerpts. Energy fractions use sums of squares. The [envelope](envelope.csv) uses non-overlapping 20 ms frames. Spectral proportions use Welch power, 100 ms Hann windows, 10 ms hop, 3,200 FFT points and no detrending. Each band includes the lower edge and excludes the upper edge, except the final band includes Nyquist.
- [Acoustic comparisons](acoustics.csv) exclude the target when computing medians and Spearman correlations with per-recording median scores. Ranks start at 1 for the smallest value including the target. The groups cover all other genuine clips, the same speaker, and each group's complete two-second excerpts. Shorter clips use their available samples. An unavailable remainder after 900 ms has a blank level.
- [Responses](responses.csv) use locally paired scores, the original clean-development thresholds and, separately, the AND thresholds fitted once on noise30. Each change compares with the original on the same seed. The two seed blocks stay separate.
- [Replacement fits](replacement.csv) substitute only the target's 30 pairs at seeds 0–29, then refit at 64 FP. A single-column substitution keeps the other detector's local original score. These hybrids isolate the contribution of each score and do not represent a single shared waveform. All 71 other recordings retain their published scores.

The original AASIST rerun matched exactly. The largest absolute MMS difference was 0.000331. Seed 26 had published score 1.0017029643, exactly the fitted standalone cutoff, and rerun score 1.0016390681. Applying that standalone cutoff to the rerun adds one FP. The clean-development decisions and both fitted AND component decisions were unchanged. For that reason the deletion analysis retains the published scores and the paired interventions use local originals. The aggregation stops if baseline errors exceed 0.001 or these clean-development or AND component decisions change.
