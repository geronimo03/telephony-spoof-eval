# Gain sweep — does changing volume change the verdict?

**Preprocessing audited. Detector inference pending.** On the original MiniIMin panel, ranking the quieter recording as genuine won 91.47% of 2,742 same-prompt comparisons. This quantifies a source bias. To measure detector sensitivity, [gain_sweep.py](../../gain_sweep.py) changes the level of each fixed two-second window independently of its label.

The **primary** grid uses −42, −36, −30 and −24 dBFS. The **secondary** grid adds −20 dBFS. Both keep the original audio, use −30 dBFS as the flip reference and retain the frozen AASIST and MMS-300M thresholds. We vary gain before 16 kHz, 8 kHz PCM and G.711 μ-law and A-law transmission. Two controls rescale a fixed decoded μ-law or A-law waveform.

### Preprocessing audit

A recording must pass every view in its profile. We reject source windows at the PCM rail, scaled peaks above 0.98, PCM saturation and output peaks at or above full scale. Counts below are unique recordings. [Aggregate CSV by exclusion reason](../gain_audit.csv) · [Korean guide](../../GAIN_SWEEP_KO.md)

| Panel and class | Source | Excluded at −24 | Excluded at −20 | Kept in both |
|---|---:|---:|---:|---:|
| MiniIMin genuine | 457 | 4 (0.88%) | 6 (1.31%) | 451 |
| MiniIMin synthetic | 2,538 | 0 (0%) | 0 (0%) | 2,538 |
| SpeechFake genuine | 100 | 2 (2%) | 14 (14%) | 86 |
| SpeechFake synthetic | 100 | 5 (5%) | 6 (6%) | 94 |
| **Total** | **3,195** | **11 (0.34%)** | **26 (0.81%)** | **3,169** |

We chose −24 dBFS after the audit, before scoring. This retains 3,184 recordings, including 12 more genuine SpeechFake clips than the secondary grid. All 15 additional exclusions at −20 dBFS came from the peak headroom check.

The original quieter-is-genuine rule scored **92.13% on 2,718 pairs** in the primary panel and **92.09% on 2,706 pairs** in the common panel. These percentages use the original RMS on each retained subset. The change from 91.47% reflects selection alone. No detector scores were used.

### Reproduce without inference

Follow the [data setup](../REPRODUCE.md), install pandas and matplotlib, and set `SF_DIR` to the prepared SpeechFake directory. The reported audit used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and SoundFile 0.13.1. Run from the repository root.

```bash
python -m unittest -v test_gain_sweep
for profile in primary secondary; do
    python gain_sweep.py audit --profile "$profile" || exit 1
    python gain_sweep.py audit --profile "$profile" --sf "$SF_DIR" || exit 1
done
python gain_sweep.py audit-summary
```

The default profile is `primary`. Under `runs/gain/common/`, `gain_audit.csv` gives class counts and `members.csv` lists the intersection by corpus and source SHA-256. All 88,732 shared inputs (3,169 × 28) matched byte-for-byte by digest. Keep the membership list, individual audits and scores local.

### Optional future scoring and comparison

Only run the following block when ready for inference with both pinned checkpoints.

```bash
for profile in primary secondary; do
    for model in aasist mms; do
        python gain_sweep.py "$model" --profile "$profile" || exit 1
        python gain_sweep.py "$model" --profile "$profile" --sf "$SF_DIR" || exit 1
    done
done
MPLBACKEND=Agg python gain_sweep.py compare
```

`compare` reads four audit files and eight score files without loading a detector. It checks input hashes and thresholds. It writes the following outputs under `runs/gain/`.

- `primary/` and `secondary/` contain full-panel curves, flip rates, error rates and MiniIMin ranks. Compare `primary/` with `common/primary/` at the same level to assess selection.
- `common/primary/` and `common/secondary/` use identical recording IDs. Check `common/repeat_check.csv` for score or decision differences on identical inputs across runs.
- `common/paired_endpoints.csv` compares −20 against −24 within the secondary run, grouped by corpus, model, channel and class. It measures score changes, decision flips, errors introduced or resolved and recordings that first flip relative to −30 when −20 is added. Comparing unmatched full panels would mix selection and gain effects.
