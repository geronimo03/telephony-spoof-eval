# Korean audio deepfake detection on telephone channels

**Do fewer missed deepfakes come at the cost of more genuine callers being flagged?** I tested frozen AASIST and MMS-300M anti-deepfake models on 3,195 Korean recordings across two datasets. I used the same two seconds of each recording to compare 16 kHz audio, 8 kHz linear PCM, G.711 μ-law and A-law, with controls for filter delay, bandwidth and input level.

**[Read the study and see all figures](korean/README.md)** · **[한국어 실험 보고서 · PDF](korean/Korean_antispoof_results_ko.pdf)** · [Design](korean/DESIGN.md) · [Reproduce the results](korean/REPRODUCE.md) · [Check counts offline](korean/check_tables.py)

On the matched MiniIMin panel, **AASIST missed 143 fewer synthetic clips after μ-law but flagged 24 more genuine clips**. MMS-300M missed 86 more synthetics, while the genuine clip still scored higher in 99.71% of matched comparisons. Most of the AASIST miss reduction was already present on the linear 8 kHz path. For MMS, companding alone added 61 net misses.

![Matched Korean panel with 457 genuine and 2,538 unique synthetic recordings](korean/matched.png)

**Why the controls matter.** The quieter clip was genuine in 91.47% of matched comparisons. Setting both classes to the same RMS level reduced AASIST's 16 kHz matched ranking from 76.73% to 58.28%. MMS flagged 0/457 genuine clips in this panel but 12/100 in the [separate SpeechFake pilot](korean/README.md#3-do-the-results-carry-over-to-speechfake) at 16 kHz. These are exploratory simulations, with no calibration on Korean data.

---

## Gain sweep — does changing volume change the verdict?

**Protocol only. Model inference is pending.** On MiniIMin, ranking the quieter recording as genuine won 91.47% of 2,742 same-prompt comparisons. That measures a dataset bias. To test whether the detectors respond to gain, [gain_sweep.py](gain_sweep.py) applies the same five RMS targets (−42, −36, −30, −24 and −20 dBFS) to every retained two-second window, regardless of label.

Compare 16 kHz, 8 kHz PCM and G.711 μ-law and A-law. Two additional controls vary gain after decoding a fixed G.711 stream. A recording is excluded across all conditions if any view fails the clipping checks. Check class-specific exclusions before interpreting results. AASIST and MMS-300M keep their original thresholds.

### Run without inference

From the repository root, follow the [environment and data setup](korean/REPRODUCE.md) and install pandas and matplotlib. Only the audits need the datasets. Set `SF_DIR` to the prepared SpeechFake folder.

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

Under `runs/gain/`, inspect `coverage.csv`, then compare score curves, false alarms, misses and decision flips relative to −30 dBFS in `curves.csv` and the PNG plots. `rank.csv` reports MiniIMin same-prompt comparisons on the retained panel. Keep raw scores local. See the [Korean guide](GAIN_SWEEP_KO.md) for interpretation and limitations.

## Earlier telephony studies

**[Why did the AND gain disappear without ItW-10602?](case10602/README.md)** One genuine recording accounted for 11 of 13 false alarms removed by the fitted AASIST gate. Doubling only that recording's noisy waveform removed the entire 30-trial advantage after refitting. [Paired probes](case10602/influence.svg) · [Reproduce](case10602/REPRODUCE.md)

**[External replication · Do the gain and endpoint effects recur?](emime/README.md)** On 13 new speakers and four cloning systems, doubling the quiet noisy input reduced AASIST misses by 15.5 percentage points but increased genuine false alarms by 19.0 points. Fading to noise reduced MMS-300M misses by 6.2 points. Most of that change came from F5-TTS and GLM-TTS. [Paired results](emime/changes.svg) · [Reproduce](emime/REPRODUCE.md)

**[EMIME telephone-channel results (한국어 PDF)](emime/EMIME_channel_results_ko.pdf)** The report introduces the [bilingual recordings and cross-lingual clones](emime/README.md#where-the-185-recordings-come-from), then compares 16 kHz, 8 kHz and G.711 under matched noise. Across both G.711 laws and SNR settings, fading to noise reduced MMS misses while genuine speech outranked its matched clones less often.

**Do the same deepfakes slip through under different noise draws?** This fork compares pretrained AASIST and MMS-300M on 72 short In-the-Wild recordings with matched simulated channel changes.

**[Case study · Why did both detectors miss ItW-28266?](case28266/README.md)** Doubling the noisy waveform corrected all 60 AASIST misses and changed no MMS decisions. On fresh draws, extending the same noisy excerpt with a brief fade and noise reduced MMS misses from 39/60 to 6/60. [See the paired results](case28266/decisions.svg).

[30-seed results](noise30/README.md) · [Reproduce the run](noise30/REPRODUCE.md) · [Original eight-condition pilot](pilot/README.md) · [AASIST adapter](aasist_adapter.py)

At 16 kHz and 10 dB SNR, MMS missed **14.94%** of fake trials across 30 fresh draws, close to the original **14.81%**. No new draw produced the exact same four misses. AASIST missed **46.91%** of fake trials. Both detectors missed ItW-28266 together on **22 of 30** draws.

![Paired decisions for the four original MMS misses across 30 noise seeds](noise30/cases.svg)

[Per-seed metrics](noise30/by_seed.csv) · [Per-recording errors](noise30/by_recording.csv) · [Original MMS study](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/pilot)

The original NAVER AASIST documentation follows.

---

# AASIST

This repository provides the overall framework for training and evaluating audio anti-spoofing systems proposed in ['AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks'](https://arxiv.org/abs/2110.01200)

### Getting started
`requirements.txt` must be installed for execution. We state our experiment environment for those who prefer to simulate as similar as possible. 
- Installing dependencies
```
pip install -r requirements.txt
```
- Our environment (for GPU training)
  - Based on a docker image: `pytorch:1.6.0-cuda10.1-cudnn7-runtime`
  - GPU: 1 NVIDIA Tesla V100
    - About 16GB is required to train AASIST using a batch size of 24
  - gpu-driver: 418.67

### Data preparation
We train/validate/evaluate AASIST using the ASVspoof 2019 logical access dataset [4].
```
python ./download_dataset.py
```
(Alternative) Manual preparation is available via 
- ASVspoof2019 dataset: https://datashare.ed.ac.uk/handle/10283/3336
  1. Download `LA.zip` and unzip it
  2. Set your dataset directory in the configuration file

### Training 
The `main.py` includes train/validation/evaluation.

To train AASIST [1]:
```
python main.py --config ./config/AASIST.conf
```
To train AASIST-L [1]:
```
python main.py --config ./config/AASIST-L.conf
```

#### Training baselines

We additionally enabled the training of RawNet2[2] and RawGAT-ST[3]. 

To Train RawNet2 [2]:
```
python main.py --config ./config/RawNet2_baseline.conf
```

To train RawGAT-ST [3]:
```
python main.py --config ./config/RawGATST_baseline.conf
```

### Pre-trained models
We provide pre-trained AASIST and AASIST-L.

To evaluate AASIST [1]:
- It shows `EER: 0.83%`, `min t-DCF: 0.0275`
```
python main.py --eval --config ./config/AASIST.conf
```
To evaluate AASIST-L [1]:
- It shows `EER: 0.99%`, `min t-DCF: 0.0309`
- Model has `85,306` parameters
```
python main.py --eval --config ./config/AASIST-L.conf
```


### Developing custom models
Simply by adding a configuration file and a model architecture, one can train and evaluate their models.

To train a custom model:
```
1. Define your model
  - The model should be a class named "Model"
2. Make a configuration by modifying "model_config"
  - architecture: filename of your model.
  - hyper-parameters to be tuned can be also passed using variables in "model_config"
3. run python main.py --config {CUSTOM_CONFIG_NAME}
```

### License
```
Copyright (c) 2021-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### Acknowledgements
This repository is built on top of several open source projects. 
- [ASVspoof 2021 baseline repo](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2)
- [min t-DCF implementation](https://www.asvspoof.org/resources/tDCF_python_v2.zip)

The repository for baseline RawGAT-ST model will be open
-  https://github.com/eurecom-asp/RawGAT-ST-antispoofing

The dataset we use is ASVspoof 2019 [4]
- https://www.asvspoof.org/index2019.html

### References
[1] AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks
```bibtex
@INPROCEEDINGS{Jung2021AASIST,
  author={Jung, Jee-weon and Heo, Hee-Soo and Tak, Hemlata and Shim, Hye-jin and Chung, Joon Son and Lee, Bong-Jin and Yu, Ha-Jin and Evans, Nicholas},
  booktitle={arXiv preprint arXiv:2110.01200}, 
  title={AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks}, 
  year={2021}
```

[2] End-to-End anti-spoofing with RawNet2
```bibtex
@INPROCEEDINGS{Tak2021End,
  author={Tak, Hemlata and Patino, Jose and Todisco, Massimiliano and Nautsch, Andreas and Evans, Nicholas and Larcher, Anthony},
  booktitle={Proc. ICASSP}, 
  title={End-to-End anti-spoofing with RawNet2}, 
  year={2021},
  pages={6369-6373}
}
```

[3] End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection
```bibtex
@inproceedings{tak21_asvspoof,
  author={Tak, Hemlata and Jung, Jee-weon and Patino, Jose and Kamble, Madhu and Todisco, Massimiliano and Evans, Nicholas},
  booktitle={Proc. ASVSpoof Challenge},
  title={End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection},
  year={2021},
  pages={1--8}
```

[4] ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech
```bibtex
@article{wang2020asvspoof,
  title={ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech},
  author={Wang, Xin and Yamagishi, Junichi and Todisco, Massimiliano and Delgado, H{\'e}ctor and Nautsch, Andreas and Evans, Nicholas and Sahidullah, Md and Vestman, Ville and Kinnunen, Tomi and Lee, Kong Aik and others},
  journal={Computer Speech \& Language},
  volume={64},
  pages={101114},
  year={2020},
  publisher={Elsevier}
}
```
