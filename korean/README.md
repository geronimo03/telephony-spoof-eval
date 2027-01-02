# Korean audio deepfake detection over simulated telephone channels

**On the matched Korean panel, μ-law moved the two detectors in opposite directions.** AASIST accepted 143 fewer synthetic recordings but falsely flagged 24 more genuine ones. MMS-300M accepted 86 more synthetic recordings, even as it ranked the genuine recording higher in 99.71% of matched comparisons. The 8 kHz PCM control helps distinguish the effect of bandwidth from the additional effect of G.711 encoding.

**[한국어 실험 보고서 · PDF](Korean_antispoof_results_ko.pdf)** · [Design before scoring](https://github.com/geronimo03/telephony-spoof-eval/blob/88772ddd7d458613d684596963fd08e5e309e8b8/korean/DESIGN.md) · [Methods](DESIGN.md) · [Reproduce](REPRODUCE.md) · [Check the tables](check_tables.py) · [Run on GitHub](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52919669977)

## What was tested?

| Dataset | Genuine | Synthetic | What can be compared |
| --- | ---: | ---: | --- |
| [MiniIMin](https://huggingface.co/datasets/MiniIMin/korean-antispoof-dataset/tree/ae7907d1d8924631af3133508699b236f379cda3) | 457 Zeroth-Korean recordings from 10 speakers | 2,538 unique Azure TTS clips, six voices | Same-prompt ranking and channel changes within recordings |
| [SpeechFake](https://github.com/YMLLG/SPEECHFAKE) Korean pilot | 100 Common Voice recordings | 100 clips from three TTS and two voice conversion systems | Error rates by system and unmatched AUROC on a fixed sample |

I kept the detectors and their In-the-Wild development thresholds frozen. Each model received the same two-second center crop of each recording in eight conditions. I compared hashes before detector-specific preprocessing. None of the 3,195 windows required padding or peak limiting. There was no added noise or threshold fitting. Each measurement describes a recording under a simulated channel. I use **false alarm** for a genuine clip flagged as synthetic and **miss** for a synthetic clip accepted as genuine.

The primary protocol has 3,199 rows. Different speakers sometimes read the same prompt, and 204 synthetic entries repeated an identical audio file. Deduplicating by audio SHA-256 left 423 distinct prompts × six voices. For the miss rate each synthetic clip counts once. For **matched rank**, each of the 457 human readings is compared with the six synthetic readings of that prompt, yielding 2,742 comparisons. A higher genuine score wins, and ties count half. The prompt IDs match, but the speakers and the exact two seconds of speech need not. The synthetic voices read prompts without cloning the original readers.

## 1. Where does the channel effect arise?

![False alarms, misses and matched ranking at native and controlled input levels on the Korean prompt panel](matched.png)

**AASIST.** The 16 kHz to μ-law comparison produced 146 corrected misses and three new misses, alongside 27 new and three resolved false alarms. Most of the miss reduction occurred before companding. The delay-matched 16 kHz path missed 161 clips, the floating-point 8 kHz path missed 33, linear PCM missed 34 and μ-law missed 32.

**MMS-300M.** Moving from 8 kHz linear PCM to μ-law alone added 63 misses and resolved two. A-law added 78 and resolved 14. The μ-law path lost only four matched wins relative to 16 kHz. A genuine recording can still score above its synthetic counterpart while both scores exceed the threshold for accepting genuine speech. Strong ranking can therefore coexist with more misses.

| Contrast | Model | False alarm change | Miss change | Matched rank change |
| --- | --- | ---: | ---: | ---: |
| 16 kHz → μ-law | AASIST | +5.25 [2.05, 9.02] | −5.63 [−6.62, −4.73] | +4.08 [0.96, 8.42] |
| 16 kHz → μ-law | MMS-300M | 0.00 [0.00, 0.00] | +3.39 [2.52, 4.26] | −0.15 [−0.45, 0.00] |
| 8 kHz PCM → μ-law | AASIST | −0.44 [−1.07, 0.00] | −0.08 [−0.24, 0.08] | −0.11 [−0.38, 0.08] |
| 8 kHz PCM → μ-law | MMS-300M | 0.00 [0.00, 0.00] | +2.40 [1.77, 3.07] | −0.18 [−0.46, −0.03] |

Changes are percentage points with descriptive 95% paired bootstrap intervals from 10,000 draws. Clusters are human speakers for false alarms and matched rank, and prompt IDs for misses, holding the six voices fixed. [All contrasts](contrasts.csv) also include a separate prompt-cluster analysis for rank. Zero observed MMS false alarms across these 457 recordings give a degenerate bootstrap interval. That cannot establish a zero false alarm rate for future callers.

[All eight conditions and counts](overall.csv) · [Paired changes and intervals](contrasts.csv)

## 2. Are the pooled error rates representative?

![AASIST false alarms by Zeroth-Korean speaker and MMS-300M misses by synthetic voice](groups.png)

At 16 kHz AASIST rejected 63 of 64 genuine clips from speaker 104 but none of 90 from speaker 118. The two speakers may also differ in recording conditions. The 10 speaker IDs provide limited evidence about new callers.

For MMS, InJoon accounts for 90 of the 96 baseline misses. Removing that voice from the comparison as a **post hoc sensitivity check** leaves six misses at 16 kHz and 54 after μ-law, both out of 2,115. Thus the direction of the change persists outside the most difficult voice. All six voices still come from one service.

[By human speaker](speakers.csv) · [By synthetic voice](voices.csv)

### Does a simple recording cue separate the labels?

At 16 kHz, median RMS was −30.80 dBFS for genuine windows and −19.49 dBFS for TTS. In a **post hoc diagnostic**, simply assigning a higher genuine score to the quieter window won **91.47%** of matched comparisons. This exposes a strong source cue. It does not identify which cue either model used.

The planned fixed-level intervention set every window to −27.62 dBFS before transmission. At 16 kHz, AASIST matched rank fell from 76.73% to 58.28%, a change of −18.45 points [−28.79, −7.63] across speaker resamples. Its μ-law rank fell from 80.82% to 55.73%. MMS-300M normalizes each input internally. At 16 kHz its decisions and matched rank were unchanged by the intervention. After μ-law, its misses rose from 182 to 219 with level matching. Scaling before encoding can change the quantized waveform.

[Signal checks](audit.csv) · [Level-only diagnostic](level_check.csv)

## 3. Do the results carry over to SpeechFake?

The second panel is a deterministic 200-clip subset of the 85,228 rows in the official cross-lingual `test_ko` metadata. I selected clips by hashing the original paths within each system before scoring. The sample balances genuine and synthetic speech by design. It cannot estimate the prevalence of spoofing in live traffic. Each system contributes 20 clips, so one additional miss changes its rate by five points.

![SpeechFake misses by generator and false alarms on 100 Common Voice clips](systems.png)

| Model | Channel | Genuine flagged | Synthetic missed | AUROC |
| --- | --- | ---: | ---: | ---: |
| AASIST | 16 kHz | 83/100 | 26/100 | 39.95% |
| AASIST | μ-law | 91/100 | 13/100 | 48.35% |
| MMS-300M | 16 kHz | 12/100 | 1/100 | 98.30% |
| MMS-300M | μ-law | 9/100 | 2/100 | 98.66% |

**The zero false alarms on MiniIMin did not carry over.** At 16 kHz, MMS flagged 12 of 100 genuine SpeechFake recordings. Under μ-law, six of those errors resolved and three appeared. All MMS misses on these two paths were EdgeTTS clips. For AASIST, μ-law corrected 13 misses but created eight new false alarms. Its AUROC remained below 50% with the original score direction. Retuning a threshold alone would leave that ordering unchanged.

Here, AUROC compares all 100 genuine scores against all 100 synthetic scores with half credit for ties. The primary panel instead compares only recordings with the same prompt ID. The two percentages answer different questions.

The same level-only diagnostic reached **88.81% AUROC** on this sample. Median RMS was −23.82 dBFS for genuine speech and −16.62 dBFS for synthetic speech. There are no reliable speaker identifiers for a speaker bootstrap. Five genuine files came from a Common Voice folder named `invalidated`. I retained the benchmark labels. A post hoc check excluding those five left 79/95 AASIST and 12/95 MMS false alarms at 16 kHz. Two SeedVC filenames reference IDs in the genuine sample, so possible content overlap remains. Language and class assignments come from the source metadata.

[All SpeechFake conditions](speechfake.csv) · [Results by system](systems.csv) · [Decision changes](speechfake_changes.csv)

## What this experiment establishes

These are exploratory measurements on fixed Korean recordings. The panels differ in material, generation, speaker composition, amplitude and capture conditions. They cannot isolate the effect of the Korean language. The [MMS-300M model card](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake#training-set) already lists Korean in DSD. Training overlap at the level of utterances, people or generators has not been ruled out.

A confirmatory study would lock the operating point and minimum effect first, then recruit new Korean speakers with verified consent and no known training overlap. Collect genuine and cloned versions matched by speaker and text across held-out systems. Randomize levels independently of class, record both ends of real calls and retain the digital PCM control. Size the evaluation around independent speakers and the required precision for false alarms. Keep any Korean calibration set disjoint from the final test.

[Data sources, environment and table definitions](REPRODUCE.md) · [Run provenance](provenance.csv)

## Gain sweep — does changing volume change the verdict?

**Protocol only. Model inference is pending.** On MiniIMin, ranking the quieter recording as genuine won 91.47% of 2,742 same-prompt comparisons. That measures a dataset bias. To test whether the detectors respond to gain, [gain_sweep.py](../gain_sweep.py) applies the same five RMS targets (−42, −36, −30, −24 and −20 dBFS) to every retained two-second window, regardless of label.

Compare 16 kHz, 8 kHz PCM and G.711 μ-law and A-law. Two additional controls vary gain after decoding a fixed G.711 stream. A recording is excluded across all conditions if any view fails the clipping checks. Check class-specific exclusions before interpreting results. AASIST and MMS-300M keep their original thresholds.

### Run without inference

From the repository root, follow the [environment and data setup](REPRODUCE.md) and install pandas and matplotlib. Only the audits need the datasets. Set `SF_DIR` to the prepared SpeechFake folder.

```bash
python -m unittest -v test_gain_sweep
python gain_sweep.py audit
python gain_sweep.py audit --sf "$SF_DIR"
```

### Optional model inference and analysis

Run these commands only when ready to score both panels with the pinned checkpoints.

```bash
for model in aasist mms; do
    python gain_sweep.py "$model" || exit 1
    python gain_sweep.py "$model" --sf "$SF_DIR" || exit 1
done
MPLBACKEND=Agg python gain_sweep.py analyze
```

Under `runs/gain/`, inspect `coverage.csv`, then compare score curves, false alarms, misses and decision flips relative to −30 dBFS in `curves.csv` and the PNG plots. `rank.csv` reports MiniIMin same-prompt comparisons on the retained panel. Keep raw scores local. See the [Korean guide](../GAIN_SWEEP_KO.md) for interpretation and limitations.
