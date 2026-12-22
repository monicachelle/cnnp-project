# Paper figures and tables (PE-CSSMNet)

All figures and tables of the paper are produced by the scripts in this folder from **your own
result files** (`runs/kaggle_zips/*.zip`, `runs/robustness/robustness.csv`). Nothing is typed in by hand.

## Run (from the `pe_cssmnet` folder)

```
python -m pip install matplotlib scipy scikit-learn python-docx onnx onnxruntime pyyaml
python paper/make_all.py
```
About 15-25 minutes (most of it is the CPU latency measurement). Afterwards, to redraw only:
`python paper/make_all.py --skip_efficiency` (~3 min), or one script: `python paper/make_all.py --only fig5_phase.py`.

Outputs in `paper/out/`:
* figures `F1 ... F9`: `.pdf` (vector, for LaTeX) and `.png` 600 dpi (for Word / slides)
* tables `T1 ... T6`: `.png` / `.pdf` image, `.tex` (LaTeX, booktabs), `.docx` (Word) and `.csv`
* intermediate: `efficiency.csv`, `features_tsne.npz`, `equivariance_demo.npz`

## Files
| Script | Makes |
|---|---|
| step0_extract_runs.py | unpacks every finished run from the zips into `_runs/` (+ `run_sources.json`) |
| step1_efficiency.py | params, FLOPs, CPU latency (PyTorch, ONNX Runtime) -> `out/efficiency.csv` |
| step2_features.py | t-SNE features and the phase-equivariance demo (needs `datasets/cache/rml2016a`) |
| fig1 ... fig9 | F1 architecture, F2 accuracy vs SNR, F3 confusion matrices, F4 t-SNE, F5 phase, F6 CFO, F7 multipath, F8 accuracy/params/latency, F9 ablation |
| table1 ... table6 | T1 datasets + setup, T2 main results, T3 significance (T3b: the distilled model), T4 complexity, T5 robustness, T6 ablation |
| common.py | paths, model names/colours/markers, IEEE style (Times New Roman, 8-9 pt) |
| tablewriter.py | writes each table as CSV + LaTeX + Word |
| captions.md | draft captions for the paper |

`_runs/` and `out/` are not pushed to GitHub (`.gitignore`).

## AI-use disclosure (IEEE policy)
IEEE requires that AI-generated content, including figures and code, is disclosed in the Acknowledgment.
Suggested text (edit to match what you actually used):
> The plotting and table-generation scripts used to produce Figs. 1-9 and Tables I-VI, and parts of the
> experiment code, were written with the assistance of Claude (Anthropic). All experiments were run, and all
> results were checked, by the authors, who take full responsibility for the content.
