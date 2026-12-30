# Which deepfakes did both detectors miss?

**At 10 dB SNR, AASIST and MMS-300M missed only one fake in common, `ItW-28266`.** AASIST caught three of the four fakes MMS missed, but missed 11 others. It also flagged 27 of 45 genuine recordings, compared with three for MMS. AASIST made the same 72 decisions at 10 dB with and without the 8 kHz round trip.

[Reproduce the run](REPRODUCE.md) · [AASIST metrics](metrics.csv) · [MMS baseline](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/pilot) · [Run settings and hashes](run.json)

## The 72-recording comparison

Each row uses the same 45 genuine and 27 fake In-the-Wild recordings from 19 speakers. A false alarm flags a genuine clip. A miss accepts a fake as genuine. Each model has its own fixed threshold. EER and ROC-AUC describe ranking across thresholds.

| Audio | AASIST false alarms | AASIST misses | AASIST EER | AASIST ROC-AUC | MMS false alarms | MMS misses | MMS EER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 23/45 | 5/27 | 31.11% | 0.7259 | 4/45 | 0/27 | 3.70% |
| 8 kHz round trip | 27/45 | 5/27 | 37.78% | 0.6864 | 1/45 | 0/27 | 2.22% |
| 8 kHz + G.711 μ-law | 27/45 | 4/27 | 40.00% | 0.6733 | 1/45 | 0/27 | 2.22% |
| 8 kHz + G.711 A-law | 27/45 | 5/27 | 40.00% | 0.6716 | 1/45 | 0/27 | 2.22% |
| 8 kHz + 20 dB noise | 26/45 | 10/27 | 53.33% | 0.5259 | 6/45 | 1/27 | 6.67% |
| 8 kHz + 10 dB noise | 27/45 | 12/27 | 55.56% | 0.4354 | 3/45 | 4/27 | 8.89% |
| 16 kHz + 20 dB noise | 24/45 | 10/27 | 51.11% | 0.5457 | 5/45 | 1/27 | 6.67% |
| 16 kHz + 10 dB noise | 27/45 | 12/27 | 55.56% | 0.4305 | 3/45 | 4/27 | 8.89% |

**Bandwidth alone** introduced four AASIST false alarms and changed no fake decisions. Adding μ-law corrected one miss relative to the bandwidth control. A-law changed no decisions.

**Noise** reduced AASIST's ROC-AUC from 0.726 to 0.430 at 16 kHz and 10 dB SNR. Changing the threshold can trade misses against false alarms, but cannot improve this ranking. The score direction stayed fixed throughout.

## Separating existing errors from new errors

Both detectors caught 22 fakes in the original excerpts. AASIST already missed the other five and continued to miss them at 10 dB. Among the 22, white noise at 10 dB produced seven new AASIST misses and four new MMS misses. One was shared, six were unique to AASIST, three were unique to MMS and both still caught 12.

| Original MMS miss at 10 dB | AASIST original | AASIST 20 dB | AASIST 10 dB | AASIST 8 kHz + 10 dB |
|---|---|---|---|---|
| ItW-3819 | Caught | Caught | Caught | Caught |
| ItW-19476 | Caught | Miss | Caught | Caught |
| ItW-28266 | Caught | Miss | Miss | Miss |
| ItW-30818 | Caught | Caught | Caught | Caught |

`ItW-19476` illustrates why a single noise draw is limiting. Its AASIST score crossed the threshold at 20 dB and moved back at 10 dB, even with the same noise waveform scaled to each SNR.

[Four cases](cases.csv) · [Overlap by condition](overlap.csv) · [New and corrected errors](paired.csv) · [Speaker sensitivity](by_speaker.csv)

The `new_*` columns in the overlap table use the 22 fakes both models caught originally. In the paired table each change uses all members of its class. AASIST's miss rate rose by 25.9 percentage points at 10 dB relative to the original, with a 95% speaker-bootstrap interval of **0.0 to 44.8 points**. Five of the seven new misses came from one speaker. The interval uses 2,000 resamples of the 11 speaker groups with fake clips and holds the threshold fixed.

## Scope and checks

- **Protocol.** The first 128 WAV entries in ZIP order provided 14 unused training clips, 42 development clips and 72 test clips. Speaker groups were disjoint across splits. The same first two seconds or less of each recording fed the original simulator. AASIST repeats each transformed excerpt to 64,600 samples. MMS used its own normalization and the original excerpt length.
- **Calibration.** On 31 genuine and 11 fake clean development clips, the nearest attainable equal-error threshold was −1.754345 in AASIST bona fide logit units. That yielded 15 false alarms and five misses. The threshold was frozen before test inference. MMS results come from the published frozen system at its own 0.936629 margin threshold.
- **Verification.** The ordered protocol fingerprint matched the MMS run. An independent reconstruction matched the sample hashes of all 42 development and 576 test inputs before padding. All 42 development scores exactly matched the upstream evaluation loop. Independent scikit-learn ROC calculations and direct error counts agreed with every AASIST row.
- **Interpretation.** This convenience sample compares two pretrained systems under simulated conditions. Training data, preprocessing and input length differ. The results do not isolate architecture effects or estimate performance on real telephone calls. A useful follow-up would test whether the shared miss persists across independent noise draws and new speakers.

OpenAI Codex implemented the adapter and ran this evaluation using the pretrained NAVER AASIST checkpoint. The frozen MMS results were reused from the earlier pilot. [Code, references and instructions](REPRODUCE.md)
