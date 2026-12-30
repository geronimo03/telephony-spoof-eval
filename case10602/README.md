# Why does one genuine recording change the value of AND?

**ItW-10602 used up the false-alarm budget that constrained MMS.** At 16 kHz and 10 dB SNR, a more permissive MMS threshold caught 45 extra fake trials but exceeded the budget by 13 false alarms. AASIST removed 13 false alarms, 11 from this one recording. Without it, MMS could use the more permissive threshold on its own.

[Reproduce the study](REPRODUCE.md) · [Threshold analysis](../and_influence.py) · [Acoustic probes](../probe_10602.py) · [Scores](probes.csv) · [Original experiment](../noise30/README.md)

![Frame levels, score changes under doubled amplitude, and the fitted AND advantage with and without ItW-10602](influence.svg)

The figure shows the original 20 ms frame levels, then 30 pairs of scores for the same noisy waveforms before and after doubling. The shaded lower-left region in B is where both scores pass the fitted fake cutoffs. In C each point comes from a separate threshold search. The highlighted counts are the two budgets used below.

## Where the 30 extra detections came from

The [original study](../noise30/run.json) used clean-development thresholds. Under those thresholds MMS detected **689** fake trials with **64** false alarms. AND detected **352** with **30** false alarms. The gain investigated here comes from selecting new thresholds on the evaluation sample. It estimates how well each rule can fit these scores.

We use the same 27 fake and 45 genuine clips with 30 noise draws per clip. A detector flags fake when its score falls strictly below the cutoff. AND requires both detectors to flag the trial. The comparisons below maximize detections under an equal false-positive (FP) cap. Thresholds are rounded for display.

| Rule on all 72 clips | MMS cutoff | AASIST cutoff | Fake trials caught / 810 | False alarms / 1,350 |
|---|---:|---:|---:|---:|
| Standalone MMS at 64 FP | 1.001703 | — | 692 | 64 |
| Relaxed MMS alone | 1.816414 | — | 737 | 77 |
| Fitted AND at 64 FP | 1.816414 | −0.149114 | 722 | 64 |

AASIST vetoed 15 true detections as well as 13 false alarms. That left **45 − 15 = 30 extra detections**, or 3.70 percentage points. Relative to standalone MMS, the paired decisions gained 43 detections and lost 13. Eleven losses came from one fake, ItW-2217. These counts refer to repeated noisy trials.

Why this genuine clip? It combined the third-lowest median MMS score with the sixth-highest median AASIST score among the 45 genuine clips. The two clips with lower MMS medians triggered more false alarms but rarely received a veto.

| Genuine recording | Standalone MMS FP | Relaxed MMS FP | Vetoed by AASIST | AND FP |
|---|---:|---:|---:|---:|
| ItW-10602 | 5 | 15 | **11** | 4 |
| ItW-28166 | 30 | 30 | 0 | 30 |
| ItW-29275 | 29 | 29 | 1 | 28 |
| Other 42 combined | 0 | 3 | 1 | 2 |

The target accounts for 11 vetoes **relative to relaxed MMS**. Its net change relative to standalone MMS is only one fewer FP. The larger benefit comes from being able to move the MMS threshold for every other clip.

[Exact cutoffs and counts](operating_points.csv) · [Recording-level changes](by_recording.csv)

## Why deleting the clip only matters after refitting

Removing its 30 trials leaves 1,320 genuine trials. At the reference false-alarm rate, the new integer cap is ⌊1,320 × 64 / 1,350⌋ = 62. Relaxed MMS now produces **77 − 15 = 62** false alarms, meeting that limit exactly.

| After omitting ItW-10602 | MMS TP / FP | AND TP / FP | Extra TP |
|---|---:|---:|---:|
| Keep the two fitted rules unchanged | 692 / 59 | 722 / 60 | +30 |
| Refit both under a cap of 62 | 737 / 62 | 737 / 62 | 0 |
| Refit both under a cap of 64 | 737 / 64 | 737 / 64 | 0 |

No fake trial was removed, so holding both rules fixed must preserve their TP difference. After refitting, the best AND rule can let every trial through its AASIST gate. Our tie rule chooses that solution. MMS gains 45 detections while AND gains 15.

Among [45 single-recording deletions](deletions.csv), only this one eliminated the advantage at 62 FP. A post hoc check dropped just the target's 11 vetoed trials. The advantage fell to zero. Dropping its other 19 instead left +29 at the same cap of 63. The result depends on the operating point. For example, with the target omitted and a cap of 59, AND still gained six detections. [Budget sweep](cap_sensitivity.csv)

## How the recording differs

The 4.966 s recording contributed only its first two seconds. The final 100 ms of that excerpt contained **47.17% of its energy**, the largest fraction of any genuine excerpt. The opening 900 ms held just 1.20%. It contained low-level signal and is described here by energy alone.

| Measure on the original excerpt | ItW-10602 | Median of 35 other complete 2 s excerpts | Median of 14 from the same speaker |
|---|---:|---:|---:|
| RMS level (dBFS) | −32.95 | −25.62 | −26.70 |
| Energy in first 900 ms | 1.20% | 37.69% | 40.17% |
| Energy in last 100 ms | 47.17% | 1.73% | 0.18% |
| Power in 2–4 kHz | 6.47% | 1.27% | 1.19% |

Nine genuine clips were shorter than two seconds. Including them, ItW-10602 ranked fifth quietest and still had the largest terminal energy fraction. Across the other 44 genuine clips, Spearman's correlation between source RMS and each clip's median noisy score was −0.877 for AASIST and +0.033 for MMS. Speaker and recording conditions can affect both quantities.

[All 45 excerpts](genuine.csv) · [Ranks, medians and correlations](acoustics.csv) · [Frame levels](envelope.csv)

## Which acoustic changes moved the decisions?

### Gain alone eliminated the fitted advantage

We doubled the entire noisy waveform, keeping SNR, timing and relative spectrum unchanged. No sample clipped. AASIST scores fell on all 60 draws. The median paired decrease was 1.873 logit units for seeds 0–29. The median MMS change was −0.005, and no decision at the relaxed MMS cutoff changed on either seed block. The adapters supply amplitude directly to AASIST and normalize each MMS input.

| Noise draws | Waveform | Relaxed MMS FP | AASIST vetoes | AND FP |
|---|---|---:|---:|---:|
| 0–29 | Original | 15 | 11 | 4 |
| 0–29 | Twice the amplitude | 15 | 0 | 15 |
| 30–59 | Original | 11 | 8 | 3 |
| 30–59 | Twice the amplitude | 11 | 0 | 11 |

Here the fitted gates are held fixed. Even at the original clean-development thresholds, AASIST false alarms rose from 0 to 22 on the first 30 draws and from 0 to 18 on the next 30. MMS made five false alarms at each level on each block.

To connect this response to the original result, we replaced only ItW-10602's scores on seeds 0–29 and refitted at 64 FP. All other trials remained unchanged. The single-model replacements deliberately mix scores from two input levels to isolate each score's contribution.

| Target scores supplied to the refit | MMS TP | AND TP | Extra TP |
|---|---:|---:|---:|
| Both at original level | 692 | 722 | +30 |
| Only AASIST at doubled level | 692 | 692 | **0** |
| Only MMS at doubled level | 693 | 722 | +29 |
| Both at doubled level | 693 | 693 | **0** |

Deletion lets MMS catch up. Amplification takes away the AASIST vetoes. Both close the gap, through different changes in the fitted rules.

[Paired responses](responses.csv) · [Target-only replacements](replacement.csv) · [Numerical checks](REPRODUCE.md#reading-the-outputs)

### Excerpt choice changed the MMS side of the problem

The remaining probes changed the source while preserving its RMS and adding exactly the same noise. The first three numeric columns use the original fitted AND gates on the target. The last column refits both rules at 64 FP after replacing both target scores. All rows use seeds 0–29.

| Source change | Relaxed MMS FP | Vetoes | AND FP | Extra TP after refit |
|---|---:|---:|---:|---:|
| Original | 15 | 11 | 4 | +30 |
| 16 → 8 → 16 kHz | 6 | 4 | 2 | +14 |
| Suppress opening 900 ms | 6 | 2 | 4 | +2 |
| Shift to 0.9–2.9 s | 0 | 0 | 0 | 0 |
| Attenuate 2–4 kHz | 18 | 14 | 4 | +50 |
| Fade out over 10 ms | 15 | 15 | 0 | +46 |
| Remove final 100 ms | 19 | 16 | 3 | +58 |

Moving the window to 0.9–2.9 s raised the median MMS score from 1.88 to 7.82 and eliminated all its relaxed false alarms. The same recording then yielded **737 vs 737** detections after refitting. Changing the window changes speech content and both boundaries, so this cannot identify a particular phonetic cue.

Suppressing the quiet opening while retaining the original timeline raised MMS scores on 27/30 draws. The advantage fell to two detections. Removing the loud ending instead increased relaxed MMS false alarms from 15 to 19 and left 16 vetoes. On fresh draws, removing that ending also increased relaxed alarms from 11 to 15. Energy concentration alone does not explain the original advantage. Each suppression changes the distribution of energy within the excerpt.

The two spectral probes moved the MMS results in opposite directions. The 8 kHz round trip reduced relaxed false alarms to six, while attenuating 2–4 kHz raised them to 18. A 10 ms fade kept the same 15 relaxed MMS alarms but AASIST vetoed all 15. These comparisons show that the two gates respond differently even when the clean RMS and added noise are matched.

## What this establishes

The original clip often fell below the relaxed MMS cutoff while clearing the AASIST cutoff. Amplifying the same mixture was sufficient to remove that pattern. Changing the speech window could remove it from the MMS side. Neither experiment establishes that the models learned a particular spoofing cue.

We chose this recording after inspecting the scores. The fitted thresholds, budget and diagnostic comparisons reuse the evaluation sample. Thirty additional noise draws test sensitivity to the noise waveform on this recording only. A claim about deployment would need thresholds selected on independent development speakers and evaluation on new speakers, recording levels and channel conditions.
