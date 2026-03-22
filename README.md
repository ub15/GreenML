# GreenML — Energy Consumption Prediction for Green Software
### Research paper implementation | 3rd year CSE project

---

## Quick start (copy-paste into WSL terminal)

```bash
# 1. Clone/copy this folder into WSL, then:
cd ~/greenml

# 2. One-time setup (installs everything)
chmod +x setup.sh && bash setup.sh

# 3. Activate the virtual environment (do this every session)
source .venv/bin/activate

# 4. Check your system — reads your CPU, verifies packages
python3 00_check_system.py

# 5. Run all 120 experiments (takes 2–5 hours, run overnight)
#    Safe to kill and restart — saves incrementally to results/greenml_raw.csv
nohup python3 01_run_experiments.py > logs/run.log 2>&1 &
#    Watch progress:
tail -f logs/run.log

# 6. Train the meta-predictor (10 minutes)
python3 02_meta_predictor.py

# 7. Generate all paper plots (2 minutes)
python3 03_generate_plots.py

# 8. Sanity check + get all paper statistics
python3 04_sanity_check.py
```

---

## Project structure

```
greenml/
├── 00_check_system.py       ← Run first. Detects CPU TDP, checks packages.
├── 01_run_experiments.py    ← Main loop: 8 models × 5 sizes × 3 repeats
├── 02_meta_predictor.py     ← Novel contribution: predict kWh before training
├── 03_generate_plots.py     ← Publication-ready PDF figures
├── 04_sanity_check.py       ← Validates results, generates paper stats
├── requirements.txt
├── setup.sh
├── data/
│   └── hardware_config.json ← Your CPU specs (auto-generated)
├── results/
│   ├── greenml_raw.csv          ← 120 experiment rows
│   ├── meta_predictor_eval.csv  ← R², MAE, RMSE for Table 2
│   └── table1_descriptive.csv   ← Descriptive stats for Table 1
├── plots/
│   ├── fig1_energy_per_model.pdf   ← RQ1 bar chart
│   ├── fig2_energy_vs_size.pdf     ← RQ2 line chart
│   ├── fig3_pareto.pdf             ← Accuracy vs energy Pareto
│   ├── fig4_time_vs_energy.pdf     ← Correlation check
│   ├── fig5_heatmap.pdf            ← Model × size heatmap
│   └── predicted_vs_actual_*.pdf   ← Meta-predictor fit
├── models/
│   └── meta_predictor_XGBoost.pkl  ← Saved best predictor
├── paper_assets/
│   ├── paper_numbers.json  ← All stats to paste into LaTeX
│   └── table1.tex          ← Ready-to-paste LaTeX table
└── logs/
    └── run.log             ← Experiment progress log
```

---

## Important: after running 00_check_system.py

1. Open `data/hardware_config.json`
2. Check your CPU model name
3. Google: `[your CPU model] TDP watts`  (e.g. "Intel i5-1235U TDP watts")
4. Update `cpu_tdp_w` in `hardware_config.json` with the real value
5. This number goes into Table 1 of your paper (Section 4.1)

---

## If CodeCarbon returns 0 kWh

This happens in WSL2 because RAPL power sensors are blocked.
The code automatically falls back to: `kWh = training_time × CPU_TDP / 3,600,000`
This is a valid approximation — mention it as a "Threat to Validity" in Section 6.

---

## Paper contribution checklist

- [ ] 120 experiments run → `results/greenml_raw.csv`
- [ ] Meta-predictor trained → R² > 0.70
- [ ] 5 figures generated in `plots/`
- [ ] Hardware specs documented in `data/hardware_config.json`
- [ ] Dataset uploaded to zenodo.org (do this after submission)

---

## Research questions answered by each script

| RQ | Script | Answer |
|----|--------|--------|
| RQ1: Which model is most/least energy-efficient? | 01 + 03 | fig1, fig3 |
| RQ2: How does dataset size scale energy use? | 01 + 03 | fig2 |
| RQ3: Can we predict energy before training? | 02 | R², MAE, MAPE |
