# GreenML: Pre-Training Energy Consumption Prediction for ML Models on CPU-Only Hardware

> **Paper:** "GreenML: Pre-Training Energy Consumption Prediction for Machine Learning Models on CPU-Only Consumer Hardware"  
> **Author:** Shaik Ayesha Sulthana — NRI Institute of Technology, Vijayawada, India  
> **Dataset:** [10.5281/zenodo.19164040](https://doi.org/10.5281/zenodo.19164040)

---

## Overview

GreenML is an empirical study measuring energy consumption of **8 ML classifiers** across **5 dataset sizes** on CPU-only consumer hardware (AMD Ryzen 9 8945HS, WSL2). We build a **meta-predictor** that estimates energy *before* training begins — enabling proactive, green model selection without additional hardware or profiling tools.

### Key findings
- **228.8× difference** in energy between most (MLP) and least (Naive Bayes) expensive models
- Dataset size scales energy by **~1.47× per doubling** (scaling exponent = 0.559)
- XGBoost achieves **94.2% accuracy at 65× lower energy** than MLP — best Pareto tradeoff
- XGBoost meta-predictor achieves **R² = 0.627** on held-out test set

---

## Results summary

| Model | Mean kWh | Mean Accuracy | Efficiency rank |
|---|---|---|---|
| MLP | 9.65e-04 | 95.0% | 8 (worst) |
| SVM_RBF | 1.96e-04 | 94.8% | 7 |
| RandomForest | 1.89e-04 | 92.7% | 6 |
| DecisionTree | 2.34e-05 | 87.3% | 5 |
| XGBoost | 1.48e-05 | 94.2% | 4 ⭐ best tradeoff |
| LogisticRegression | 1.23e-05 | 80.7% | 3 |
| KNN | 5.90e-06 | 92.4% | 2 |
| NaiveBayes | 4.22e-06 | 80.5% | 1 (cheapest) |

---

## Repository structure

```
GreenML/
├── 00_check_system.py       ← Verify environment, detect CPU TDP
├── 01_run_experiments.py    ← 120 training runs with CodeCarbon
├── 02_meta_predictor.py     ← Train & evaluate meta-predictor
├── 03_generate_plots.py     ← Generate all paper figures
├── 04_sanity_check.py       ← Validate results, generate paper stats
├── requirements.txt
├── data/
│   └── hardware_config.json
├── results/
│   ├── greenml_raw.csv          ← 120 experiment rows (also on Zenodo)
│   ├── meta_predictor_eval.csv
│   └── table1_descriptive.csv
├── plots/
│   ├── fig1_energy_per_model.pdf
│   ├── fig2_energy_vs_size.pdf
│   ├── fig3_pareto.pdf
│   ├── fig4_time_vs_energy.pdf
│   └── fig5_heatmap.pdf
└── paper_assets/
    ├── main_final.tex
    └── table1.tex
```

---

## Reproducing the experiments

### Requirements
- Linux or WSL2 (Ubuntu 20.04+)
- Python 3.10+
- No GPU required — CPU only

### Setup

```bash
git clone https://github.com/YOURUSERNAME/GreenML.git
cd GreenML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run in order

```bash
python3 00_check_system.py      # Check system, save hardware config
python3 01_run_experiments.py   # Run 120 experiments (2-5 hours)
python3 02_meta_predictor.py    # Train meta-predictor
python3 03_generate_plots.py    # Generate paper figures
python3 04_sanity_check.py      # Validate + paper statistics
```

---

## Hardware used

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 9 8945HS |
| Cores | 16 physical / 16 logical |
| Clock | 3.99 GHz |
| TDP | 54 W |
| RAM | 7.4 GB |
| OS | Ubuntu 24.04 LTS (WSL2) |
| Python | 3.12.3 |

> **Note on energy measurement:** WSL2 blocks RAPL hardware counters.
> Energy is estimated as `E_kWh = (train_time_s × TDP_W) / 3,600,000`.
> This is standard for constrained environments (see paper Section III-A).

---

## Meta-predictor results

| Regressor | CV R² | Test R² | MAE (kWh) | MAPE % |
|---|---|---|---|---|
| Linear Regression | -0.99 ± 1.92 | -0.20 | 2.22e-04 | 10295 |
| Ridge | -0.79 ± 1.64 | -0.08 | 2.11e-04 | 9289 |
| **XGBoost** | **0.48 ± 0.42** | **0.63** | **1.13e-04** | **3609** |

---

## Citation

```bibtex
@inproceedings{sulthana2026greenml,
  title     = {{GreenML}: Pre-Training Energy Consumption Prediction
               for Machine Learning Models on {CPU}-Only Consumer Hardware},
  author    = {Sulthana, Shaik Ayesha},
  booktitle = {Proceedings of [Conference Name]},
  year      = {2026},
  note      = {Dataset: https://doi.org/10.5281/zenodo.19164040}
}
```

---

## License

Code: [MIT License](LICENSE) | Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
