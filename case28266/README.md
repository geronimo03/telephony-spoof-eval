# Why did both detectors miss ItW-28266?

**Two different sensitivities produced the same wrong decision.** On the noisy two-second excerpt, doubling the entire waveform corrected every AASIST miss and changed no MMS-300M decisions. MMS responded strongly to noise strength, frequency and how the excerpt ended. Even extending the clip with noise after a short fade corrected 33 of 39 MMS misses on fresh draws.

[Reproduce the study](REPRODUCE.md) · [Original 30-seed experiment](../noise30/README.md) · [Condition counts](conditions.csv) · [Level check](levels.csv) · [Duration check](context.csv)

![Miss counts for the level and noise experiments, followed by the independent fixed-prefix experiment](decisions.svg)

ItW-28266 is labeled fake in In-the-Wild. A miss means a detector accepted it as genuine at its frozen clean-development threshold. The [earlier experiment](../noise30/by_recording.csv) identified this clip because it accounted for 22 of the 43 shared misses at 16 kHz and 10 dB SNR. We selected it after seeing those results. This is an exploratory case study.

## 1. Both detectors were already close to a mistake

Both models caught the original two-second excerpt. Among the 22 fakes AASIST caught clean, this one was **closest to the decision threshold**. For MMS it ranked second closest among all 27 fakes. Across the first 30 draws at 10 dB, the median shift toward genuine speech ranked only eighth for AASIST and tenth for MMS among the 27 fakes. A relatively ordinary shift could push an already marginal decision across the threshold.

![Frame energy across the full recording, with a quiet opening and the section after two seconds marked](envelope.svg)

| Acoustic measure | ItW-28266 | Median of 26 other fakes | Median of 9 other fakes in the same speaker group |
|---|---:|---:|---:|
| RMS level | −34.36 dBFS | −27.62 dBFS | −27.88 dBFS |
| Peak level | −15.40 dBFS | −9.80 dBFS | −9.49 dBFS |
| End of quiet opening, energy estimate | 360 ms | 245 ms | 230 ms |
| Power below 200 Hz | 54.69% | 13.74% | 23.31% |
| Power from 200 Hz to 1 kHz | 41.64% | 74.92% | 67.69% |
| Power at or above 4 kHz | 1.00% | 0.09% | 0.13% |

The excerpt had the lowest RMS and the highest share of power below 200 Hz in the [fake cohort](fake_cohort.csv). During the first 360 ms its RMS was −71.4 dBFS, compared with −33.5 dBFS over the rest. The original recording lasts 2.961 seconds. The pilot stopped while the recording still contained substantial energy.

## 2. AASIST changed its decision when only the level changed

With the original 30 draws and 30 additional draws, AASIST missed **60/60** times and MMS missed **41/60** times at 10 dB. Multiplying the already noisy waveform by two raised its level by 6.02 dB without altering SNR, timing or spectral proportions. The waveform stayed below clipping. AASIST then missed **0/60**, while MMS missed the same 41 draws. All three spectrally matched comparison fakes also had zero AASIST misses after doubling, down from 14, 27 and 30 misses out of 30.

AASIST receives the waveform at its supplied amplitude. The MMS pipeline normalizes each input before scoring. This difference is consistent with the observation. The experiment cannot identify the internal feature responsible.

### Would setting a common level help?

A follow-up used all 17 clips with the same speaker label. Each clip received 30 matched draws at 10 dB. Gain was determined from clean RMS and applied to the whole mixture.

| Level setting | AASIST misses on the target | AASIST misses on 9 other fakes | AASIST false alarms on 7 genuine clips |
|---|---:|---:|---:|
| Original | 30/30 | 182/270 | 72/210 |
| Set to the target's quiet level | 30/30 | 270/270 | 0/210 |
| Set to the other fakes' median level | 0/30 | 185/270 | 39/210 |

At the quiet level AASIST called **all 510 noisy trials genuine**. Raising the target to the median level fixed this case but slightly increased misses on the other nine fakes. MMS made identical decisions at all three levels, with 22 target misses, 15 other fake misses and zero false alarms. The levels were chosen from this evaluation sample. A deployable gain rule would require a separate development set and new speakers.

[Level scores](level_scores.csv) · [All level results, including clean trials](levels.csv)

## 3. MMS was sensitive to the noise spectrum and the end of the excerpt

**Noise strength.** MMS missed 0/60 at 20 dB, 2/60 at 15 dB and 41/60 at 10 dB. AASIST missed 60/60 at all three SNRs. Adding noise only to the quiet opening at its original local amplitude produced no MMS misses and 60 AASIST misses. Leaving the opening clean and adding noise over the rest produced 51 MMS misses. The opening alone cannot explain the shared error.

**Frequency.** At 10 dB overall SNR, the [median signal-to-noise ratio by band](band_snr.csv) was +23.6 dB below 200 Hz, +2.7 dB at 1–2 kHz and −7.5 dB at 2–4 kHz. The strongest masking by this measure did not predict the most errors. Holding the total noise energy fixed and moving it between equal-width bands gave the following results.

| Where the noise was placed | AASIST misses | MMS misses |
|---|---:|---:|
| 0–1 kHz only | 60/60 | 11/60 |
| 1–2 kHz only | 59/60 | 60/60 |
| Everywhere except 1–2 kHz | 60/60 | 16/60 |
| Full band | 60/60 | 41/60 |

The first two rows compare equal bandwidths. The last two test redistribution of full-band noise. Removing noise from 1–2 kHz corrected 28 MMS misses and introduced three. This implicates the spectral distribution of noise for this clip. It does not establish a universal spoofing cue in that band. Filtering the original below 200 Hz also failed to rescue AASIST, which then missed even the noise-free clip.

### Does MMS need the missing 0.961 seconds of speech?

The initial full-recording test reduced MMS misses from 41/60 to 3/60. It also lowered the absolute noise amplitude because the longer clip has lower average power. A separate test used **60 fresh seeds, 60–119**, keeping the first two seconds byte-for-byte identical before detector preprocessing. The same noise continued afterwards.

| Input | Median whole-input SNR | AASIST misses | MMS misses |
|---|---:|---:|---:|
| First 2.000 s | 10.00 dB | 60/60 | 39/60 |
| Actual first 2.600 s | 9.49 dB | 60/60 | 26/60 |
| Actual full 2.961 s | 8.93 dB | 60/60 | 10/60 |
| 2.961 s with the source faded over 10 ms after 2 s, then noise alone | 8.30 dB | 60/60 | 6/60 |

Extra spoken material was unnecessary for the improvement. The result is consistent with sensitivity to input duration, the final boundary, whole-input normalization or temporal pooling. These tests do not separate those mechanisms. AASIST also missed the clean full recording, and its repeat-to-length preprocessing changes with duration.

[Main scores](scores.csv) · [Matched context scores](context_scores.csv) · [Full condition definitions](REPRODUCE.md)

## What this establishes

The strongest evidence concerns changes to this specific waveform. Level alone reversed AASIST's errors. For MMS, changing the noise spectrum or the input ending changed the outcome while gain alone did not. The data cannot identify the generator, establish a shared acoustic artifact, or estimate performance on real calls. A next test should vary level and endpoint policy independently on new speakers, using both genuine and fake clips.

OpenAI Codex implemented and ran the tests using the original pretrained checkpoints. The three studies produced 3,959 paired input evaluations, including controls and repeated conditions. Every pair was checked against regenerated audio hashes. The repository contains numeric scores and derived figures only, with no source recordings or speaker names added.
