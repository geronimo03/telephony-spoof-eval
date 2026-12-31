# Do the ItW-28266 sensitivities recur on new speakers?

**AASIST responded to gain across all four cloning systems, at a cost to genuine speech. MMS-300M responded to how the clip ended, with much larger effects on some systems than others.** Neither intervention reliably improved the ordering of genuine speech and its matched clones.

[Design](DESIGN.md) · [Reproduce](REPRODUCE.md) · [All paired effects](comparisons.csv) · [By speaker](by_speaker.csv) · [Scores](scores/) · [Original case](../case28266/README.md)

## Where the 185 recordings come from

The [EMIME project](https://cordis.europa.eu/project/id/213845) studied how to preserve a speaker’s voice across languages in speech translation. Its [Mandarin–English database](https://www.pure.ed.ac.uk/ws/portalfiles/portal/15467021/The_EMIME_Mandarin_Bilingual_Database.pdf) contains natural speech recorded under controlled conditions. We used the [RVCBench bilingual subset](https://huggingface.co/datasets/Nanboy/RVCBench/blob/main/dataset.md) and the [pinned cross-lingual release](https://huggingface.co/datasets/Nanboy/RVCBench-Cloned-Speech/tree/365897b08925e241672731f25bcb5edc5857417f) for the genuine targets and their existing synthetic counterparts.

For an English target, the genuine recording is the speaker reading the English text. The cloning systems used a Mandarin recording of that speaker as the voice prompt to synthesize the requested English text. For Mandarin targets the languages are reversed. Each target has one clone from each of CosyVoice 2, F5-TTS, GLM-TTS and Qwen3-TTS. The count below excludes the prompts.

| Target language | Speakers | Genuine | Clones | Total |
|---|---:|---:|---:|---:|
| English | 13 | 26 | 104 | 130 |
| Mandarin | 11 | 11 | 44 | 55 |
| **Combined** | **13 unique** | **37** | **148** | **185** |

The [fixed sample](manifest.csv) covers 25 distinct requested texts. All 13 speakers are native Mandarin speakers. Eleven contributed targets in both languages. Speaker and text matches follow the release metadata. Original sample rates differ by class (96 kHz genuine, 24 kHz synthetic), so we focus on changes within each recording. See the [selection criteria](REPRODUCE.md) and [selection code](../emime_select.py).

## Telephone-channel extension

**[Read the Korean report (PDF)](EMIME_channel_results_ko.pdf)** · [Inference run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52901538593)

We simulated telephone channels on the recordings. TX10 fixes the input SNR at 10 dB over the first two seconds. RX10 matches the received residual SNR to 10 dB over that same prefix. Across μ-law and A-law in these two settings, doubling the mixture lowered AASIST misses by 12.4–13.2 percentage points and raised genuine false alarms by 8.5–12.1 points. Fading to noise lowered MMS-300M misses by 4.8–6.0 points while the share of pairs in which genuine speech outranked its clone fell by 7.9–11.3 points.

The [channel protocol (한국어)](../EMIME_CHANNEL_PROTOCOL.ko.md) adds an 8 kHz round trip, linear PCM16, G.711 μ-law and A-law, with delay and SNR controls. The original findings below describe the 16 kHz experiment. The extension is exploratory on these same 13 speakers.

From the repository root, run the following with the NumPy, SciPy and SoundFile versions in [Reproduce](REPRODUCE.md).

```bash
python -m unittest -v test_emime test_emime_g711 test_emime_channels test_emime_channel_run test_emime_channel_stats
python emime_channel_run.py audit
```

The tests use synthetic signals and published scores. The audit fetches missing source audio from the pinned release, verifies the source and historical input hashes, and writes per-speaker signal checks under `runs/emime_channels/audit/`. Add `--cache-only` to prohibit downloads. Neither command loads a detector. Keep audio and run files outside Git.

## Original 16 kHz results

The original evaluation used the same 185 recordings at 16 kHz without a telephone codec.

Start with the first two seconds at the [original case's](../case28266/README.md) quiet level of −34.36 dBFS and add white noise at 10 dB SNR. Either double the entire mixture, continue the source and noise to 2.961 seconds, or fade the source over 10 ms after two seconds while the noise continues to 2.961 seconds. Both longer inputs preserve the exact same prefix. Each target gets five paired noise draws. The clean controls use the same interventions without added noise.

| Input at 10 dB | AASIST misses | AASIST false alarms | MMS misses | MMS false alarms |
|---|---:|---:|---:|---:|
| Quiet 2 s prefix | 100.0% | 0.0% | 91.5% | 0.5% |
| Double the mixture | 84.5% | 19.0% | 91.7% | 0.5% |
| Continue the recording | 100.0% | 0.0% | 89.1% | 0.0% |
| Fade to noise | 100.0% | 0.0% | 85.3% | 1.0% |

A miss accepts a clone as genuine. A false alarm rejects genuine speech. Each speaker has equal weight in these percentages. There are 740 clone trials and 185 genuine trials per noisy condition. Two speakers contributed two targets each, the others three, so [raw counts](rates.csv) give slightly different percentages. All decisions use the original clean In-the-Wild thresholds.

![Changes in speaker-weighted errors by detector, system and intervention. Doubling lowers AASIST misses but increases false alarms. Fading reduces MMS misses most for F5-TTS and GLM-TTS.](changes.svg)

## Doubling shifted both classes toward fake in AASIST

At the quiet level AASIST accepted all 925 noisy trials as genuine. Doubling reduced the average genuine-class score for every speaker, both on genuine speech and on clones from each of the four systems. The average drops were nearly identical for genuine speech (1.59 logit units) and clones (1.60).

- AASIST corrected **113 of 740 misses** across 11 speakers. The speaker-weighted change was −15.5 percentage points (95% speaker bootstrap interval −21.8 to −9.4).
- It also introduced **36 false alarms on 185 genuine trials** across eight speakers, up 19.0 points (+9.7 to +29.2).
- A genuine recording outranked its matched clone 39.7% of the time before doubling and 39.9% afterward. The interval for that change spanned −5.0 to +5.4 points. More clones crossed the threshold without convincing evidence of better separation.
- MMS changed **one of 925 decisions** under doubling, adding one F5-TTS miss. Its preprocessing normalizes each waveform, which is consistent with the small response. AASIST retains the supplied amplitude.

The same manipulation on clean prefixes changed no MMS decisions. For AASIST it lowered clean misses by 9.3 points while increasing false alarms by 38.5 points. Treating a gain increase as a fix would overlook the genuine recordings.

## MMS responded differently to the two endings

For MMS the fade corrected 56 noisy misses and introduced nine. Ten speakers had fewer net misses and three had no net change. The mean clone score moved toward fake for all 13 speakers. Genuine scores moved in that direction for 12, though only three genuine decisions changed (one correction and two new false alarms). Continuing the original recording corrected 33 misses and introduced 16.

| Cloning system | AASIST after doubling | MMS after continuing | MMS after fading |
|---|---:|---:|---:|
| CosyVoice 2 | −8.2 | +1.8 | +1.0 |
| F5-TTS | −32.1 | −11.3 | −16.2 |
| GLM-TTS | −9.7 | −0.3 | −9.2 |
| Qwen3-TTS | −12.1 | 0.0 | −0.5 |
| **All clones** | **−15.5** | **−2.4** | **−6.2** |

Values are changes in miss rate in percentage points relative to the quiet prefix. Negative means fewer misses. The MMS fade interval was −8.8 to −3.7 points. The interval for continuing the recording included zero (−5.6 to +0.8). Comparing the two equal-length endings directly, MMS missed 3.8 points more with the source present than with fading (−1.0 to +8.1). The data leave uncertainty about which ending performs better.

F5-TTS and GLM-TTS accounted for **46 of the 47 net corrections** under fading. MMS still missed 85.3% of noisy clones overall. Its [matched ranking](matched_ranking.csv) went from 69.4% to 65.8% (change −3.6 points, interval −9.2 to +1.7). Lower misses at this threshold alone give little reason to append a noise tail in deployment.

## Checks that change the interpretation

**The apparent AASIST endpoint result depends on gain.** At the quiet level, all decisions already favored genuine speech. Fading increased average genuine-class scores for both classes across all 13 speakers, but no decision changed. At the prior median level of −27.62 dBFS, fading increased misses from 77.8% to 98.8% and reduced false alarms from 24.4% to 1.0%. At the [reference level](REPRODUCE.md#signals-and-thresholds), fading also increased misses, from 37.6% to 58.8%. Gain can conceal an endpoint response at a fixed threshold.

**Noise had a larger effect on MMS than either intervention.** On clean quiet prefixes MMS missed 21.5% of clones and falsely rejected 38.5% of genuine speech. With 10 dB noise these became 91.5% and 0.5%. Fading to silence on clean input reduced misses to 12.2% while false alarms reached 39.7%. The [language breakdown](by_language.csv) shows the noisy AASIST gain and MMS fade effects in both target languages. Eleven Mandarin targets are too few to support a language comparison.

**The endpoint experiment changes several things at once.** Identical prefixes isolate what happened after two seconds. Longer inputs change the effective SNR over the full recording and which samples AASIST repeats to fill its window. They change the normalization and amount of context for MMS. The results establish sensitivity to these input changes. They cannot isolate a learned endpoint cue or establish that the detectors used synthesis artifacts.

## Scope and provenance

The speakers are new to this project's evaluation and threshold selection. [EMIME](https://arxiv.org/html/2602.00443v1#A2) does not appear in the documented sources for [AASIST](https://github.com/clovaai/aasist), [MMS pretraining, §4.2](https://arxiv.org/pdf/2305.13516#page=13) or [NII detector training](https://github.com/geronimo03/AntiDeepfake/blob/78d6c85c860b9d11892ac99360db53f4662a6e1c/protocols/README.md). Individual identities cannot be audited across all training corpora. The source sample rates also differ between genuine and synthetic speech. Within-recording interventions hold that source fixed.

The [manifest](manifest.csv) and scoring code were locked before inference. OpenAI Codex implemented and ran this replication using the released recordings and pretrained detectors. The [workflow](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52753359268) produced 22,200 scores on 11,100 verified inputs. All intervals use 10,000 paired speaker resamples. They describe variability across 13 speakers under these conditions. Repeating noise draws adds no independent speakers. See [methods and limitations](REPRODUCE.md) for selection, hash checks, licenses and inference settings.
