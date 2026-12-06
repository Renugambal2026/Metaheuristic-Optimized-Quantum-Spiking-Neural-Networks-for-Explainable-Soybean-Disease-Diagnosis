# Soybean Disease Diagnosis with FLO-, APO- and SSMO-Optimised Quantum Spiking Neural Networks

Code, data and results for the manuscript
**"An Explainable Expert-System Approach to Soybean Disease Diagnosis Using FLO-, APO- and SSMO-Driven Quantum Spiking Neural Networks"** (target journal: *Artificial Intelligence in Agriculture*).

A quantum-inspired spiking neural network (QSNN) is tuned by three bio-inspired metaheuristics: Frilled Lizard Optimization (FLO), the Artificial Protozoa Optimizer (APO) and the Sooty Shearwater Migration Optimizer (SSMO). The three hybrids are compared with random search, an untuned QSNN, an MLP, an RBF-kernel SVM and a random forest on the original UCI Soybean (Large) dataset.

## Repository structure

```
.
├── data/
│   ├── soybean.arff          # original UCI Soybean (Large): 683 cases, 35 nominal attributes, 19 classes
│   └── README.md             # source and licence of the data
├── src/
│   ├── core.py               # data loading/encoding, QSNN model, FLO / APO / SSMO / random-search optimisers
│   ├── run.py                # nested 10-run experiment (tuning + final training + baselines)
│   ├── analyze.py            # metrics, statistics, 15 figures, 5 tables -> results/
│   └── make_content.py       # writes manuscript/content.json (IMRaD text filled with the results)
├── manuscript/
│   ├── build_docx.js         # builds the Word manuscript from content.json + figures
│   └── Soybean_QSNN_FLO_APO_SSMO_Manuscript.docx
├── results/
│   ├── raw/run0..9.pkl       # per-run predictions, probabilities, hyper-parameters, convergence
│   ├── figures/fig01..fig15  # all figures (PNG, 200 dpi)
│   ├── tables.json           # all table values
│   └── run_log.txt           # log of the reported experiment
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/soybean-qsnn-flo-apo-ssmo.git
cd soybean-qsnn-flo-apo-ssmo
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# CPU-only PyTorch (smaller download), optional:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Building the Word file also needs Node.js (≥ 18) and `npm install docx`.

## Reproducing the results

```bash
cd src
python run.py            # all 10 runs (≈ 30 min on 2 CPU cores); or e.g.  python run.py 0 1   for selected runs
python analyze.py        # figures -> results/figures, tables -> results/tables.json
python make_content.py   # manuscript text -> manuscript/content.json
cd ../manuscript
npm install docx
node build_docx.js       # -> manuscript/manuscript.docx
```

The saved results in `results/raw/` let you run `analyze.py` straight away, without repeating the experiment. All random seeds are fixed: outer splits use seeds 100–109, inner splits 200–209 and optimisers 1000 + 10·run + k. Small numerical differences can still appear between PyTorch versions and CPUs.

## Method summary

| Component | Setting |
|---|---|
| Encoding | One-hot per nominal attribute, with "missing" kept as an explicit level (133 binary inputs) |
| QSNN | Rate-coded Bernoulli input → quantum spiking layer, current I = sin²(θ·x + b + γU), LIF neurons with soft reset → LIF readout (19 classes); surrogate-gradient training with Adam |
| Tuned hyper-parameters | hidden neurons [16, 128], time steps [4, 16], threshold [0.2, 1.5], leak β [0.5, 0.99], log10 lr [−3, −1.5], log10 weight decay [−6, −2] |
| Optimisers | FLO, APO, SSMO and random search: population 10, 60 fitness evaluations each |
| Fitness | (1 − macro-F1) + 0.1 × cross-entropy on an inner 25 % validation split |
| Protocol | 10 stratified 70/30 outer splits; tuning on inner split; retrain best config; evaluate on the outer test set |
| Statistics | Friedman test + pairwise Wilcoxon signed-rank tests with Holm correction |

## Main results (test set, mean ± SD over 10 runs)

| Model | Macro-F1 (%) | Accuracy (%) |
|---|---|---|
| SSMO-QSNN | 95.52 ± 1.34 | 93.56 ± 1.41 |
| FLO-QSNN | 94.99 ± 1.45 | 92.24 ± 2.03 |
| APO-QSNN | 93.11 ± 7.91 (median 95.88) | 92.00 ± 4.41 |
| Random search QSNN | 93.21 ± 3.75 | 91.17 ± 3.69 |
| Untuned QSNN | 95.11 ± 1.40 | 92.83 ± 1.02 |
| SVM-RBF | 96.83 ± 0.79 | 94.44 ± 1.42 |

The Friedman test over the QSNN variants was not significant (χ² = 6.56, p = 0.161).

## Notes and limitations

- The quantum neurons are **simulated classically** (quantum-inspired). No quantum hardware is used.
- **SSMO** is implemented from the bird's migration, dynamic-soaring and pursuit-diving behaviours (`run_ssmo` in `src/core.py`). Check these update rules against the original SSMO publication and adjust them if they differ.
- FLO and APO follow the update rules in their original publications (Abu Falahah et al., 2024; Wang et al., 2024).
- Energy is estimated from spike counts and synaptic operations, not measured on neuromorphic hardware.

## Citation

If you use this code, please cite the manuscript (citation to be added after publication) and the dataset:

> Michalski, R.S., Chilausky, R.L. (1980). Soybean (Large) [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/90/soybean+large

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (UCI Machine Learning Repository).
