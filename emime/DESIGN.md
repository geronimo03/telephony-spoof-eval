# Replication design

[Original case](../case28266/README.md) · [Scoring protocol](../emime_probes.py) · [Locked manifest](manifest.csv)

**Question.** Does the response on ItW-28266 recur on external speakers and other synthesis systems? The case motivated two predictions. Doubling a quiet noisy input should push AASIST toward the fake class with little change in MMS decisions. Extending an unchanged two-second prefix, even with only noise after a fade, should reduce MMS misses. Genuine speech checks whether a drop in misses comes at a cost.

## Primary comparisons

Use the original clean-development thresholds and 16 kHz mono waveforms. At 10 dB of added white noise on the first two seconds, start at the case's clean-prefix RMS of −34.36 dBFS. Compare that prefix against each of three variants.

1. Double the entire prefix mixture (+6.02 dB).
2. Continue the same recording and the same scaled noise to 2.961 seconds.
3. Extend to 2.961 seconds with a 10 ms half-cosine fade of the source after 2 seconds, retaining the identical noise.

The primary outcomes are paired changes in fake misses and genuine false alarms for **both** detectors. Analyze each cloning system separately and pool clones with equal weight per system. Keep the genuine recording once per target. Report both directions of decision changes and within-detector changes in scores, where higher means more genuine. Look for concentration in a few speakers and systems.

## Controls and inference

The previous study's median anchor (−27.62 dBFS), a reference level with headroom, and clean versions are controls. Comparing the two long endings directly keeps their duration and added noise identical. Each endpoint contrast changes the amount of audio available to the detector. Neither the noise-only tail nor the original continuation preserves the SNR over the full window by design.

The manifest fixes 26 English and 11 Mandarin targets before scoring. Each has one genuine source and four clones. No models, thresholds or examples are selected based on new scores. Each target uses five shared noise draws, scaled separately for each recording. Average repeated draws and targets inside each speaker before averaging the 13 speakers. Estimate descriptive 95% intervals by resampling entire speakers 10,000 times, keeping all paired conditions together. Treat these as exploratory comparisons on one external corpus.
