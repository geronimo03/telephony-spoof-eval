# Do the same deepfakes slip through under different noise draws?

**MMS-300M missed about four fakes per draw at 10 dB, just as in the original pilot. None of the 30 fresh draws produced exactly the original four misses.** At 16 kHz, the miss count ranged from two to six out of 27. Eleven distinct fakes slipped through at least once.

[Reproduce the experiment](REPRODUCE.md) · [Per-seed results](by_seed.csv) · [Per-recording counts](by_recording.csv) · [Run settings](run.json) · [Original pilot](../pilot/README.md)

## Which failures repeated?

The [original four MMS misses](../pilot/cases.csv) were selected using seed 1234. The table shows fresh misses out of 30 draws per clip at 16 kHz and 10 dB SNR. A shared miss means both detectors accepted the same fake on the same draw.

| Fake recording | AASIST | MMS-300M | Both | What repeated |
|---|---:|---:|---:|---|
| ItW-3819 | 1 | 30 | 1 | MMS missed it on every draw. |
| ItW-19476 | 19 | 6 | 3 | Both detectors changed decisions across draws. |
| ItW-28266 | 30 | 22 | 22 | This one clip accounted for 22 of the 43 shared misses. |
| ItW-30818 | 0 | 29 | 0 | AASIST caught it every time. |

![Paired decisions for the four pilot cases under each noise seed at 16 kHz and after the 8 kHz round trip](cases.svg)

The original four clips accounted for 87 of 121 MMS misses. Seven other clips contributed 34. At 20 dB and 16 kHz, all 15 MMS misses came from ItW-3819. These frequencies show which failures persist when only the noise waveform changes.

## Across all 72 recordings

The experiment uses 45 genuine and 27 fake clips from 19 speakers. Each row summarizes 30 evaluations on the same 72 clips. A miss accepts a fake as genuine. A false alarm flags a genuine clip. The threshold for each model stays fixed at its original clean-development value. EER and ROC-AUC describe ranking across thresholds.

| Model | Channel | SNR | Miss rate | False alarm rate | Mean EER ± SD | Mean ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| AASIST | 16 kHz | 20 dB | 37.41% | 54.52% | 50.40% ± 2.10% | 0.5307 |
| AASIST | 8 kHz round trip | 20 dB | 35.06% | 58.15% | 51.21% ± 2.12% | 0.5193 |
| AASIST | 16 kHz | 10 dB | 46.91% | 59.26% | 54.91% ± 2.30% | 0.4196 |
| AASIST | 8 kHz round trip | 10 dB | 47.28% | 59.85% | 54.64% ± 1.89% | 0.4230 |
| MMS-300M | 16 kHz | 20 dB | 1.85% | 8.30% | 5.56% ± 1.23% | 0.9920 |
| MMS-300M | 8 kHz round trip | 20 dB | 1.73% | 8.81% | 4.72% ± 0.96% | 0.9933 |
| MMS-300M | 16 kHz | 10 dB | 14.94% | 4.74% | 6.84% ± 1.54% | 0.9760 |
| MMS-300M | 8 kHz round trip | 10 dB | 14.44% | 4.59% | 6.59% ± 1.73% | 0.9762 |

[Means, standard deviations and ranges](summary.csv) · [Paired changes from the noise-free reference](paired.csv) · [Bandwidth changes](bandwidth.csv) · [Detector overlap](overlap.csv)

- **Noise sensitivity.** At 16 kHz, moving from the original excerpts to 10 dB raised AASIST's miss rate from 18.52% to 46.91% and MMS's from 0% to 14.94%. AASIST's ROC-AUC was below 0.5 on all 30 of these draws. Adjusting the threshold alone cannot improve that ranking.
- **Bandwidth.** At 10 dB the round trip introduced five MMS misses and corrected nine across 810 paired fake trials. For AASIST it introduced seven and corrected four. Both net changes were under half a percentage point. The original identical decisions across bandwidths did not hold on every draw.
- **Overlap.** A rule that flags a clip whenever either detector flags it would have missed 43/810 fake trials (5.31%) at 16 kHz and 10 dB. It would also have flagged 834/1,350 genuine trials (61.78%). MMS alone flagged 64/1,350 (4.74%). The gain in recall comes with a substantial cost.

## How much uncertainty remains?

Standard deviations above measure variation across noise draws on a fixed sample. For uncertainty across speakers, the analysis first averages paired changes over draws for each recording, then resamples speaker groups within each class 2,000 times. The 95% intervals for the increase in miss rate at 16 kHz and 10 dB were **5.9 to 45.3 percentage points** for AASIST and **4.9 to 30.6 points** for MMS. The thresholds stay fixed throughout.

One speaker contributed 152 of AASIST's 233 newly missed fake trials at 16 kHz and 10 dB. Only 11 speakers supplied fake clips. Thirty draws test sensitivity to simulated white noise on these particular excerpts. They add no new speakers, speech content or generators. A useful next test would repeat the paired comparison on new speakers with recorded background noise.

## Data and validation

OpenAI Codex implemented and ran the experiment with the original pretrained checkpoints. The split, first two seconds or less per recording and preprocessing match the [pilot protocol](../pilot/REPRODUCE.md). Noise seeds 0–29 produced 8,640 new inputs and 17,280 model scores. Seed 1234 was reserved for replication and is excluded from the reported means.

Both detectors reproduced the original eight control rows. Independent checks verified input hashes, signal-to-noise ratios, per-seed ROC metrics and paired error counts. Local CPU spot checks of 1,920 scores gave the same decisions as the [eight GitHub Actions jobs](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52745419585).

The score files contain raw AASIST bona fide logits and MMS genuine-minus-fake margins. Higher values favor genuine speech. Join by recording ID and seed within each condition. The [control file](controls.csv) provides labels. The [settings](run.json) include the frozen thresholds.

| Input | 20 dB scores | 10 dB scores |
|---|---|---|
| 16 kHz | [scores_snr20.csv](scores_snr20.csv) | [scores_snr10.csv](scores_snr10.csv) |
| 8 kHz round trip | [scores_band8_snr20.csv](scores_band8_snr20.csv) | [scores_band8_snr10.csv](scores_band8_snr10.csv) |
