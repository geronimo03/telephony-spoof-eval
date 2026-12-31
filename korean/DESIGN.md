# Korean speech at frozen operating points

**Question.** When we pass the same two seconds of Korean speech through a narrowband channel, do changes in errors at fixed thresholds track changes in genuine–synthetic ordering? Primary comparison: μ-law versus the original 16 kHz window. Separate the effect of companding by comparing each law against the identical 8 kHz linear PCM path. No added noise. These are simulations, not calls.

## Source and inclusion

Use the full [MiniIMin Korean anti-spoof protocol](https://huggingface.co/datasets/MiniIMin/korean-antispoof-dataset/tree/ae7907d1d8924631af3133508699b236f379cda3). Labels identify Zeroth-Korean and Azure TTS. The viewer alone omits the synthetic rows. The pinned CSV and audio digest map are checked in [the runner](../korean_run.py). No license was visible on the dataset page at selection. Consult the sources and applicable terms before reuse. Keep media, transcripts and the original CSV local.

* 457 source utterance IDs, 10 human speaker prefixes, six named synthetic voices per ID. The last numeric field indexes the prompt. The six TTS files for a repeated prompt are byte-identical across its source speakers, verified before scoring.
* Score all 457 genuine recordings and 423 × 6 distinct TTS files once per condition. Collapse 204 extra file entries by SHA-256. Reject any missing, contradictory or unexpected record. No score-based exclusions. This is prompt matching by ID, not independent transcription verification or speaker matching. The centered windows need not contain the same words or phonemes.
* Compare each real recording with its six corresponding syntheses, reusing scores for repeated prompts. These 2,742 comparisons are dependent. The voices belong to one TTS service. They are not six independent engines.

## Signal and decision rules

1. Decode mono 16 kHz as float32. Center-crop 32,000 samples to reduce onset, offset and duration differences. Repeat from the beginning if shorter, count wraps. Fail on silent windows. No VAD or input denoising.
2. Score native level on wide16, delay16 (40 samples), band8 (float), pcm8 (linear PCM16), mulaw and alaw. Use the [existing causal filters and G.711 implementation](../emime_channels.py). All narrowband paths return to 16 kHz at the detector boundary. Delay controls for filter latency. Bandwidth contrasts include resampling. Count PCM saturation.
3. For level16 and level_mu, set the **input** RMS to the earlier In-the-Wild reference level also used in EMIME (−27.6195 dBFS), capped at unit peak. Log any cap. Compare to the respective native-level paths. This intervention may interact with quantization.
4. Reuse [frozen pilot adapters](../repeat_noise.py) with AASIST bona fide logit ≥ −1.754345178604126 or MMS-300M anti-deepfake real minus fake logit ≥ 0.9366294275969267 predicting genuine. No training, calibration, threshold search, checkpoint selection or Korean development set. AASIST repeats the window to 64,600 samples. MMS normalizes each waveform. Check that both models saw identical rendered input bytes before model-specific operations.

## Estimands

* False alarms / all genuine clips, misses / all distinct synthetic clips. Higher is worse. Count changes in both directions on the same recordings. Compare each model to itself before comparing models.
* Matched ranking = mean of 1 for a higher genuine score, ½ for a tie and 0 otherwise across the 457 × 6 pairs. Higher is better. This is not global AUROC. Report by voice and by source speaker.
* For changes in percentage points use 10,000 paired cluster bootstrap draws, seed 20261231, percentile 95% intervals. Resample genuine speakers for false alarms and ranking. Resample prompt IDs for misses and a separate rank sensitivity analysis. Preserve the full voice panel. These are conditional summaries, not joint uncertainty over people, texts and systems. Ten humans provide limited precision. No multiplicity-adjusted tests or population claims.

## Second corpus, separate estimand

Attempt the official [SpeechFake](https://github.com/YMLLG/SPEECHFAKE) cross-lingual test_ko partition. Fix selection before scores by ascending hex SHA-256 of UTF-8 `korean-v1:` plus the original relative path, within model. Take 100 CommonVoice and 20 each from CosyVoice, EdgeTTS, MeloTTS, OpenVoice and SeedVC. Keep the original labels. Convert to mono 16 kHz before the same views. Report errors by system and an **unmatched** genuine-versus-spoof AUROC with half credit for ties. No cross-corpus pooling, speaker-pair assumption or speaker bootstrap without IDs. Report acquisition failures. Do not replace difficult examples.

These evaluations are exploratory. Corpus, synthesis, content, speaker, recording environment and prior model exposure may all be confounded. They cannot identify a language effect. For confirmation, freeze the primary contrasts, thresholds and minimum relevant effect before accessing a new test set. Collect disjoint speakers and texts, established model-training exclusions, unseen generators, genuine and cloned speech matched by speaker and content, and real call paths with capture provenance.
