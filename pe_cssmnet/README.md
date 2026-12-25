# PE-CSSMNet

**A small, phase-robust neural network for recognising radio modulation types.**

PE-CSSMNet (Phase-Equivariant Complex Selective State-Space Network) looks at a short burst of a
received radio signal and tells you how it was modulated: BPSK, QPSK, 16-QAM, FM and so on. This is
called automatic modulation classification (AMC). It is used in spectrum monitoring, cognitive radio
and any receiver that has to work out what kind of signal it is listening to before it can decode it.

The project extends **CDSCNN** (Xiao, Yang and Feng, *IEEE Transactions on Instrumentation and
Measurement*, 2023), a complex-valued depthwise-separable CNN. The reproduction of that baseline is in
`../cdscnn_baseline/`.

---

## Why this project

A real receiver almost never knows the exact phase of the incoming carrier. The same QPSK signal can
arrive rotated by any angle. Most AMC networks, CDSCNN included, have to *learn* to cope with this from
data, and they still lose accuracy when the rotation is one they did not see often during training.

PE-CSSMNet is built so that this problem cannot happen:

* **Phase equivariance by design.** The signal is kept as complex numbers throughout the network, and
  every layer is built so that rotating the input by an angle φ simply rotates every internal feature by
  the same φ. The final features are rotation-invariant, so the prediction is identical for any carrier
  phase. This is guaranteed by the maths, not learned, and it needs no data augmentation.
* **Selective state-space memory.** A complex, Mamba-style state-space block gives the network a memory
  of how the signal evolves over time. The input-dependent parts of that memory use only rotation-invariant
  quantities, so the equivariance is preserved.
* **Small and fast.** About 60k parameters and 3.9 M operations per 128-sample signal, compared with 335k
  parameters and 38.8 M operations for CDSCNN (all counted with `eval/count_ops.py`).

## How it works

```
I/Q signal ─► RMS normalisation ─► complex stem ─► 3 × PE-CDSC blocks ─► 2 × PE-CSSM blocks
           ─► 5 rotation-invariant statistics per channel ─► small MLP ─► modulation class
```

* **PE-CDSC**: complex depthwise-separable convolution with magnitude-only normalisation and ModReLU.
* **PE-CSSM**: complex selective state-space block. Its step size, input and output gates are computed from
  |x| and the phase *difference* between neighbouring samples, both of which are unaffected by rotation.
* **Invariant head**: per channel, the mean and spread of |z|, |mean z|, and two normalised higher-order
  moments (the classic cumulant-style features that help separate 16-QAM from 64-QAM).

The code is in `models/`. `tests/test_rotation.py` checks the equivariance numerically.

## Results

Four public datasets, three random seeds each, identical training settings for every model.
Overall accuracy over all SNRs (mean ± std):

| Dataset | PE-CSSMNet (ours) | CDSCNN | MDSCNet | MAMCA |
|---|---|---|---|---|
| RadioML2016.10a | 61.14 ± 0.22 | 62.23 ± 0.30 | **62.56 ± 0.52** | 58.76 ± 0.80 |
| RadioML2016.10b | 63.18 ± 0.05 | 64.50 ± 0.06 | **64.72 ± 0.05** | 61.04 ± 0.58 |
| RML22 | 65.61 ± 0.03 | 69.05 ± 0.08 | **69.95 ± 0.21** | 65.00 ± 0.08 |
| RadioML2018.01A (2% subset) | 50.01 ± 0.43 | 49.55 ± 0.46 | **50.43 ± 0.69** | 24.84 ± 2.68 |
| Parameters (10a) | 59.5k | 335.1k | 47.7k | 30.4k |

What the numbers say, honestly:

* On clean test data the best baseline (MDSCNet) is ahead by about 1.4 points on RadioML2016 and about
  4 points on RML22. On RadioML2018 there is no significant difference to CDSCNN or MDSCNet.
* Under **carrier-phase rotation**, PE-CSSMNet loses exactly 0.0 points. CDSCNN loses up to 1.7 (10a) and
  2.3 (10b) points, MDSCNet 1.3 and 1.8. On RadioML2016.10b, PE-CSSMNet has the best worst-case accuracy
  of all models.
* Under a **carrier frequency offset** of 5·10⁻³ cycles/sample on 10b, it keeps 50.1% against 38.5% for
  CDSCNN.
* It needs **5.6× fewer parameters and about 10× fewer operations than CDSCNN**. For 128-sample signals on a laptop
  CPU (batch 1, one thread) it is the fastest of the four models in PyTorch (9.0 ms); with ONNX Runtime it takes
  2.6 ms and MDSCNet is faster (1.6 ms).
* Limitation: the state-space block scans the signal step by step, so for long 1024-sample signals it is
  slower than the convolutional baselines.

All figures and tables, including significance tests, are produced from the logged runs by the scripts in
`paper/`.

## Datasets

| Dataset | Classes | SNR range | Length | Signals |
|---|---|---|---|---|
| RadioML2016.10a (DeepSig) | 11 | −20 to 18 dB | 128 | 220,000 |
| RadioML2016.10b (DeepSig) | 10 | −20 to 18 dB | 128 | 1,200,000 |
| RML22 (Sathyanarayanan et al.) | 11 | −20 to 20 dB | 128 | 462,000 |
| RadioML2018.01A (DeepSig), 2% stratified subset | 24 | −20 to 30 dB | 1024 | 51,168 |

The datasets are not included in this repository. Download them from their publishers and place them in
`datasets/`. Every dataset is split 72 / 8 / 20 % (train / validation / test) within each
(class, SNR) group, with a fixed split per seed so every model sees the same data.

## Repository layout

```
pe_cssmnet/
  models/      complex layers, PE-CDSC, PE-CSSM, PE-CSSMNet and the baselines (CDSCNN, MDSCNet, MAMCA)
  data/        dataset loading, caching and splits (RadioML2016, RML22, RadioML2018 subset)
  configs/     one YAML file per model and dataset
  eval/        robustness tests (phase, CFO, multipath), CPU latency, metrics
  scripts/     dataset preparation and checks, run queues for Kaggle
  notebooks/   Kaggle training launcher
  tests/       unit tests, including the phase-rotation test
  paper/       scripts that build every figure and table of the paper
  train.py     training script shared by all models
```

## Getting started

```bash
python -m pip install -r requirements.txt
python scripts/prepare_datasets.py        # convert the datasets once and save the splits
python scripts/check_data.py              # sanity checks
python -m pytest tests -q                 # includes the rotation-invariance test

python train.py --config configs/pe_cssmnet_v2b_rml2016a.yaml --seed 0     # train (GPU recommended)
python eval/robustness.py --run_dir runs/pe_cssmnet_v2b_rml2016a/seed0     # phase / CFO / multipath tests
python paper/make_all.py                                                    # all figures and tables
```

Training settings shared by every model: Adam (lr 1e-3, weight decay 5e-4), batch 256, up to 100 epochs,
learning rate halved after 5 epochs without improvement, early stopping after 15, gradient clipping at 1.0,
per-signal RMS power normalisation. The best validation checkpoint is the one that is tested.

## Acknowledgements

* CDSCNN: C. Xiao, S. Yang and Z. Feng, "Complex-Valued Depthwise Separable Convolutional Neural Network
  for Automatic Modulation Classification," *IEEE Trans. Instrum. Meas.*, 2023.
* Datasets: DeepSig (RadioML2016.10a/b, RadioML2018.01A) and the RML22 authors.
* GPU time: Kaggle.

Parts of the code were written with the help of an AI assistant (Claude, Anthropic). All experiments
were run and checked by the author.

## Author

Monica, Year 2 project (CNNP), 2026.
