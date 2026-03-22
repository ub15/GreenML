"""
01_run_experiments.py
Runs 120 training experiments (8 models × 5 dataset sizes × 3 repeats)
and logs energy consumption via CodeCarbon.

Expected runtime: 2–5 hours on a mid-range laptop.
Run overnight: nohup python3 01_run_experiments.py > logs/run.log 2>&1 &
"""

import time, json, warnings, os
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from tqdm import tqdm
from rich.console import Console
from rich.table import Table

warnings.filterwarnings("ignore")
console = Console()

# ── CodeCarbon ──────────────────────────────────────────────────────────────
from codecarbon import EmissionsTracker

# ── scikit-learn models ──────────────────────────────────────────────────────
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# ── Config ───────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

RANDOM_STATE = 42
N_FEATURES   = 20
N_INFORMATIVE = 10
TEST_SIZE    = 0.2
N_REPEATS    = 3

DATASET_SIZES = [500, 2_000, 10_000, 30_000, 80_000]

# Load hardware config written by 00_check_system.py
try:
    HW = json.loads(Path("data/hardware_config.json").read_text())
    CPU_TDP = HW.get("cpu_tdp_w", 35.0)
    CPU_BRAND = HW.get("cpu_brand", "Unknown")
except FileNotFoundError:
    console.print("[yellow]⚠ data/hardware_config.json not found. Run 00_check_system.py first.[/yellow]")
    CPU_TDP = 35.0
    CPU_BRAND = "Unknown"

# ── Model registry ────────────────────────────────────────────────────────────
def get_models():
    """Returns fresh model instances (avoids state leakage between runs)."""
    return {
        "RandomForest":       RandomForestClassifier(
                                  n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
        "XGBoost":            XGBClassifier(
                                  n_estimators=100, eval_metric="logloss",
                                  random_state=RANDOM_STATE, verbosity=0, n_jobs=1),
        "SVM_RBF":            Pipeline([
                                  ("scaler", StandardScaler()),
                                  ("svm", SVC(kernel="rbf", random_state=RANDOM_STATE))]),
        "KNN":                Pipeline([
                                  ("scaler", StandardScaler()),
                                  ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=1))]),
        "LogisticRegression": Pipeline([
                                  ("scaler", StandardScaler()),
                                  ("lr", LogisticRegression(
                                      max_iter=500, random_state=RANDOM_STATE, n_jobs=1))]),
        "DecisionTree":       DecisionTreeClassifier(random_state=RANDOM_STATE),
        "MLP":                Pipeline([
                                  ("scaler", StandardScaler()),
                                  ("mlp", MLPClassifier(
                                      hidden_layer_sizes=(64, 32),
                                      max_iter=300, random_state=RANDOM_STATE))]),
        "NaiveBayes":         GaussianNB(),
    }

MODEL_HYPERPARAMS = {
    "RandomForest":       {"n_estimators": 100},
    "XGBoost":            {"n_estimators": 100, "learning_rate": 0.1},
    "SVM_RBF":            {"kernel": "rbf"},
    "KNN":                {"n_neighbors": 5},
    "LogisticRegression": {"max_iter": 500},
    "DecisionTree":       {"max_depth": "None"},
    "MLP":                {"hidden_layers": "64,32", "max_iter": 300},
    "NaiveBayes":         {},
}

# ── Single experiment ─────────────────────────────────────────────────────────
def run_single(model_name: str, model, X_tr, X_te, y_tr, y_te,
               n_rows: int, repeat: int) -> dict:
    """Train one model, measure energy, return result dict."""

    tracker = EmissionsTracker(
        save_to_file=False,
        log_level="error",
        measure_power_secs=1,
        allow_multiple_runs=True,
    )

    tracker.start()
    t_start = time.perf_counter()
    model.fit(X_tr, y_tr)
    t_end = time.perf_counter()
    kg_co2 = tracker.stop()

    preds = model.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1  = f1_score(y_te, preds, average="weighted", zero_division=0)
    elapsed = t_end - t_start

    # Convert kg CO2 → kWh (India grid: ~0.82 kg CO2 per kWh)
    # CodeCarbon uses regional factor; we store both
    kwh = kg_co2 / 0.82 if kg_co2 > 0 else (elapsed * CPU_TDP) / 3_600_000

    hp = MODEL_HYPERPARAMS.get(model_name, {})

    return {
        "timestamp":      datetime.now().isoformat(),
        "model":          model_name,
        "n_rows":         n_rows,
        "n_features":     N_FEATURES,
        "n_informative":  N_INFORMATIVE,
        "n_estimators":   hp.get("n_estimators", 0),
        "train_time_s":   round(elapsed, 6),
        "kg_co2":         round(kg_co2, 10) if kg_co2 else 0,
        "kwh":            round(kwh, 10),
        "accuracy":       round(acc, 6),
        "f1_score":       round(f1, 6),
        "cpu_tdp_w":      CPU_TDP,
        "cpu_brand":      CPU_BRAND,
        "repeat":         repeat,
        "hyperparams":    json.dumps(hp),
    }


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    console.print("\n[bold green]GreenML Experiment Runner[/bold green]")
    console.print(f"CPU: {CPU_BRAND}  |  Est TDP: {CPU_TDP}W\n")

    total = len(DATASET_SIZES) * len(get_models()) * N_REPEATS
    console.print(f"Total runs: [bold]{total}[/bold] "
                  f"({len(DATASET_SIZES)} sizes × {len(get_models())} models × {N_REPEATS} repeats)\n")

    results = []
    out_path = Path("results/greenml_raw.csv")

    with tqdm(total=total, desc="Experiments", unit="run") as pbar:
        for size in DATASET_SIZES:
            # Generate dataset once per size
            X, y = make_classification(
                n_samples=size,
                n_features=N_FEATURES,
                n_informative=N_INFORMATIVE,
                n_redundant=4,
                n_clusters_per_class=2,
                random_state=RANDOM_STATE,
            )
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
            )

            for name, _ in get_models().items():
                for rep in range(N_REPEATS):
                    # Fresh model instance each run
                    model = get_models()[name]
                    try:
                        row = run_single(name, model, X_tr, X_te, y_tr, y_te,
                                         size, rep)
                        results.append(row)

                        pbar.set_postfix({
                            "model": name[:10],
                            "rows":  size,
                            "kWh":   f"{row['kwh']:.2e}",
                            "acc":   f"{row['accuracy']:.3f}",
                        })
                    except Exception as e:
                        console.print(f"\n[red]Error: {name} size={size} rep={rep}: {e}[/red]")
                        results.append({
                            "model": name, "n_rows": size, "repeat": rep,
                            "error": str(e), "kwh": None, "accuracy": None,
                        })

                    pbar.update(1)

                    # Save incrementally — safe if you kill the process
                    pd.DataFrame(results).to_csv(out_path, index=False)

    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)

    console.print(f"\n[bold green]Done![/bold green]")
    console.print(f"Results saved → [cyan]{out_path}[/cyan]")
    console.print(f"Total rows: {len(df)}")
    console.print(f"\nRun next: [bold]python3 02_meta_predictor.py[/bold]")

    # Quick summary table
    table = Table(title="Energy summary (mean kWh per model)", show_lines=True)
    table.add_column("Model", style="bold")
    table.add_column("Mean kWh", justify="right")
    table.add_column("Mean Accuracy", justify="right")
    table.add_column("Mean Time (s)", justify="right")

    clean = df.dropna(subset=["kwh", "accuracy"])
    agg = clean.groupby("model").agg(
        kwh=("kwh", "mean"),
        acc=("accuracy", "mean"),
        t=("train_time_s", "mean"),
    ).sort_values("kwh", ascending=False)

    for name, row in agg.iterrows():
        table.add_row(
            name,
            f"{row['kwh']:.4e}",
            f"{row['acc']:.4f}",
            f"{row['t']:.2f}",
        )

    console.print(table)


if __name__ == "__main__":
    main()
