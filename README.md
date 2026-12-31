# Audio deepfake detection over telephone channels

**Eunsoo Cho** · [Korean speech study](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/README.md) · [EMIME study](emime/README.md) · [Reproduction guides](#reproduce-the-experiments) · [Original AASIST documentation](#aasist)

I simulate telephone channels to test how bandwidth, codecs, noise, and recording level affect **AASIST** and **MMS-300M**. I measure missed deepfakes, false alarms on genuine speech, and how often genuine recordings score higher than their synthetic counterparts.

On MiniIMin’s Korean recordings, switching from 16 kHz to G.711 μ-law reduced AASIST’s miss rate from **6.90% to 1.26%** but raised its false alarm rate from **44.64% to 49.89%**. MMS-300M’s miss rate rose from **3.78% to 7.17%** on the same clips.

## Research index

Study titles open the results. Code links open the experiment branches or the source files on `main`.

### Korean and bilingual speech

**Reports in Korean** · [MiniIMin and SpeechFake (PDF)](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/Korean_antispoof_results_ko.pdf) · [EMIME telephone channels (PDF)](emime/EMIME_channel_results_ko.pdf)

| Study and results | What the experiment showed | Code |
| --- | --- | --- |
| [MiniIMin · Korean text to speech](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/README.md#does-a-simple-recording-cue-separate-the-labels) | At 16 kHz, AASIST ranked genuine speech higher in 76.73% of 2,742 same-prompt pairs before level matching and 58.28% after. [Channels](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/matched.png) · [Voices](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/groups.png) | [korean-antispoof](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/korean-antispoof) |
| [SpeechFake Korean subset](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/README.md#3-do-the-results-carry-over-to-speechfake) | At 16 kHz, MMS-300M flagged 12 of 100 genuine SpeechFake clips and 0 of 457 on MiniIMin. [Five synthesis and conversion systems](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/systems.png) | [korean-antispoof](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/korean-antispoof) |
| [EMIME cross-lingual replication](emime/README.md#original-16-khz-results) | Across 13 bilingual speakers and four cloning systems, doubling the noisy input at 10 dB SNR cut AASIST’s miss rate by 15.5 percentage points and raised its false alarm rate by 19.0 points. [Figure](emime/changes.svg) | [emime-replication](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/emime-replication) |
| [EMIME telephone channels](emime/README.md#telephone-channel-extension) | Under G.711 μ-law and A-law, fading speech to noise reduced MMS-300M misses but also reduced how often genuine speech outranked its matched clone. [Protocol](EMIME_CHANNEL_PROTOCOL.ko.md) | [emime-telephony-96a7ea5](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/emime-telephony-96a7ea5) |

### In-the-Wild experiments

The pilot used 45 genuine and 27 fake recordings from 19 speakers. The follow-ups test which errors persist when the noise, input level, or excerpt changes.

| Study and results | What the experiment showed | Code |
| --- | --- | --- |
| [Eight-condition pilot](pilot/README.md) | At 10 dB SNR, the two detectors missed only one fake in common, ItW-28266. AASIST flagged 27 genuine clips and MMS-300M flagged three. | [main · evaluation](evaluate_itw.py) |
| [30 noise draws](noise30/README.md) | At 16 kHz and 10 dB, no draw reproduced the original four MMS-300M misses exactly. Both models missed ItW-28266 on 22 of 30 draws. [Figure](noise30/cases.svg) | [noise30](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/noise30) |
| [ItW-28266 · Gain and noise spectrum](case28266/README.md) | Doubling the noisy waveform at fixed SNR corrected all 60 AASIST misses. MMS-300M still missed the same 41 trials. [Paired decisions](case28266/decisions.svg) | [case28266](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/case28266) |
| [ItW-28266 · Common input level](case28266/README.md#would-setting-a-common-level-help) | At the target’s quiet level, AASIST accepted all 510 noisy trials as genuine across 17 clips with the same speaker label. [Counts](case28266/levels.csv) | [levels28266](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/levels28266) |
| [ItW-28266 · Duration and endpoint](case28266/README.md#does-mms-need-the-missing-0961-seconds-of-speech) | Keeping the first two seconds identical and fading to noise reduced MMS-300M misses from 39/60 to 6/60 on fresh draws. [Counts](case28266/context.csv) | [context28266](https://github.com/geronimo03/telephony-spoof-eval/tree/experiment/context28266) |
| [ItW-10602 · Combining detectors](case10602/README.md) | At a fixed false alarm budget, the fitted two-detector rule caught 30 more fake trials than MMS-300M alone. Removing this genuine clip and refitting erased the gain. [Figure](case10602/influence.svg) | [main · threshold analysis](and_influence.py) |

**Scope.** These simulations are exploratory. The noise trials reuse the same clips, and both EMIME studies use the same [185 recordings](emime/README.md#where-the-185-recordings-come-from). The ItW-10602 analysis fitted thresholds on the evaluation sample. Performance on real calls remains an open question.

## Reproduce the experiments

[Korean evaluation](https://github.com/geronimo03/telephony-spoof-eval/blob/experiment/korean-antispoof/korean/REPRODUCE.md) · [EMIME replication](emime/REPRODUCE.md) · [EMIME channel run](https://github.com/geronimo03/telephony-spoof-eval/actions/runs/52901538593) · [In-the-Wild pilot](pilot/REPRODUCE.md) · [30 noise draws](noise30/REPRODUCE.md) · [ItW-28266 studies](case28266/REPRODUCE.md) · [ItW-10602 study](case10602/REPRODUCE.md)

<details>
<summary>Noise experiment figure, trial counts, and model references</summary>

At 16 kHz and 10 dB SNR, MMS-300M missed 14.94% of fake trials over 30 fresh noise draws, compared with 14.81% in the pilot. AASIST missed 46.91% of fake trials over those draws.

![Paired decisions for the four original MMS misses across 30 noise seeds](noise30/cases.svg)

[Per-seed metrics](noise30/by_seed.csv) · [Per-recording errors](noise30/by_recording.csv) · [AASIST adapter](aasist_adapter.py) · [Original MMS study](https://github.com/geronimo03/AntiDeepfake/tree/78d6c85c860b9d11892ac99360db53f4662a6e1c/experiments/telephony/pilot)

</details>

---

The original NAVER AASIST documentation follows.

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
