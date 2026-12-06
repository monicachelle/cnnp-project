# CDSCNN: Automatic Modulation Classification (one file, one command)

Re-implementation of: C. Xiao, S. Yang, Z. Feng, "Complex-Valued Depthwise Separable Convolutional
Neural Network for Automatic Modulation Classification", *IEEE Trans. Instrum. Meas.*, vol. 72, 2023.

## Folder

```
CDSCNN_AMC/
├── main.py            <- ALL the code (model, data, training, testing, figures, report)
├── data/              <- put RML2016.10a.tar.bz2 (or the .pkl) here; optional: RML2016.10b
├── requirements.txt
├── README.md
└── .venv/             <- your Python environment
```
A `results/` folder is created automatically when you run `main.py`.

## Run (VS Code terminal)

```powershell
cd C:\Monica\Year2\EvenSem\CNNP\CDSCNN_AMC\CDSCNN_AMC
.venv\Scripts\Activate.ps1
python main.py --quick      # 5-minute trial, to check everything works
python main.py              # the real experiment (many hours on a CPU)
```

### Windows: `WinError 4551` loading PyTorch

Some Windows Application Control policies block PyTorch DLLs inside a project
virtual environment. This is a machine policy issue, not a Python code error;
do not disable or work around that policy. Use a Python interpreter approved
by your administrator instead. In PowerShell, deactivate this environment and
check which interpreter will run:

```powershell
deactivate
(Get-Command python).Source
python -c "import torch; print(torch.__version__)"
python main.py --quick
```

If that interpreter is still the blocked `.venv`, select an approved Python
interpreter in VS Code and run `main.py` with its full executable path. The
approved interpreter must have the packages listed in `requirements.txt`
installed.

| Command | What it does |
|---|---|
| `python main.py` | full experiment. If it was stopped earlier, it **continues** where it stopped. If it already finished, it only re-tests and rebuilds the report (a few minutes). |
| `python main.py --quick` | trial run: 10% of the data, 2 epochs (results go to `results_quick/`) |
| `python main.py --finish` | stop training now and make the results with the best model saved so far |
| `python main.py --retrain` | delete old results and train from zero |
| `python main.py --no-open` | don't open the report in the browser |
| `python fig10_gradcam.py` | Grad-CAM++ heat maps (paper Fig. 10) -> `results/fig10_gradcam_18dB.png` |

To pause training, press **Ctrl+C**. To continue, run `python main.py` again.

## What you get (in `results/`)

| File | Meaning |
|---|---|
| `RESULTS_REPORT.html` | the full report in plain language: open it in a browser (it opens automatically) |
| `RESULTS_REPORT.txt` | the same report as text |
| `fig6_accuracy_vs_snr.png` | accuracy vs noise level (paper Fig. 6) |
| `fig7_confusion_4dB.png` | confusion matrix at 4 dB (paper Fig. 7) |
| `fig5_tsne_18dB.png`, `fig5_tsne_-4dB.png` | learned features (paper Fig. 5) |
| `fig9_complex_plane_18dB.png` | complex-valued features (paper Fig. 9) |
| `fig_training_curves.png`, `fig_confusion_all_snr.png` | training progress, confusion over all SNRs |
| `results.json`, `accuracy_per_snr.csv` | all numbers (CSV opens in Excel) |
| `cross_dataset_10b/` | cross-dataset test (paper Fig. 8), only if RadioML2016.10b is in `data/` |
| `best_model.pt`, `checkpoint_last.pt` | the trained model and the resume point |

**Paper targets (RadioML2016.10a):** overall accuracy 62.63 %, average accuracy 0–18 dB 91.60 %,
0.33 M parameters.
