# PE-CSSMNet

**Phase-Equivariant Complex Selective State-Space Network** for lightweight, robust automatic
modulation classification (AMC). It extends the base paper CDSCNN (Xiao, Yang, Feng, IEEE TIM 2023),
whose reproduction is in `../cdscnn_baseline/`.

- Complex-valued depthwise separable backbone in which **every layer is phase-equivariant**:
  rotating the input by any carrier phase leaves the prediction unchanged.
- A **complex selective state-space (Mamba-style) memory** for temporal context at low SNR.
- About **39k parameters** (limit 80k).

Baselines: CDSCNN (the base paper, unchanged), MDSCNet (Symmetry 2026), MAMCA (pure-PyTorch
re-implementation), CDSCNN with random-phase augmentation.

## Status (4-week plan)

- [x] Week 0: CDSCNN baseline reproduced (60.90% on RML2016.10a; paper 62.63%)
- [ ] Week 1: repo, data loaders, splits, complex layers, PE-CSSMNet, baselines, tests (CPU)
- [ ] Week 2: main runs on RML2016.10a/10b (GPU, 3 seeds)
- [ ] Week 3: RML22, RML2018 subset, ablations, robustness and latency (CPU)
- [ ] Week 4: statistics, figures, paper

## Layout (filled in step by step)

```
pe_cssmnet/
  configs/    paths_example.yaml (copy to paths_local.yaml), one YAML per model x dataset
  data/       loaders, splits, impairments (phase, CFO, multipath)
  models/     complex layers, PE-CDSC, PE-CSSM, PE-CSSMNet, cdscnn, mdscnet, mamca
  eval/       accuracy vs SNR, robustness, latency, ONNX/INT8, statistics, plots
  tests/      rotation (phase-equivariance), shapes, parameter count
  scripts/    check_env.py, inspect_datasets.py, ...
  notebooks/  Colab and Kaggle launchers
```

## Setup (Windows laptop, VS Code terminal)

**1. Python packages** (Python 3.12):
```powershell
cd C:\Monica\Year2\EvenSem\CNNP\cnnp-project\pe_cssmnet
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/check_env.py
```

**2. Datasets:** they live in `pe_cssmnet/datasets/` (git-ignored, never pushed):

| File | Where it comes from |
|---|---|
| `RML2016.10a_dict_optimized.pkl` | copied from the CDSCNN baseline (already done) |
| `RML2016.10b.tar.bz2` -> `RML2016.10b.dat` | Google Drive folder `CNNP_datasets`, then extracted |
| `RML22.01A` | Google Drive folder `CNNP_datasets` |
| RML2018 | **not on the laptop**: used on Kaggle only (`pinxau1000/radioml2018`) |

**3. Inspect the formats:**
```powershell
python scripts/inspect_datasets.py --root datasets
```

**4. Local paths:** copy `configs/paths_example.yaml` to `configs/paths_local.yaml` and check `data_root`.

## Rules

- Same training settings for every model; all runs log a results CSV, TensorBoard logs and test predictions.
- Debug on CPU with a small subset before any GPU run.
- No result is reported that did not come from a logged run.
