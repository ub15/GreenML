"""
02_meta_predictor.py
Trains the meta-predictor: given model config + dataset metadata,
predict kWh before training begins. This is the novel contribution of the paper.
"""

import json, warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
from rich.console import Console
from rich.table import Table

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
import joblib

warnings.filterwarnings("ignore")
console = Console()
Path("models").mkdir(exist_ok=True)
Path("plots").mkdir(exist_ok=True)

# ── Load & clean data ─────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv("results/greenml_raw.csv")
    df = df.dropna(subset=["kwh", "accuracy"])
    df = df[df["kwh"] > 0]
    console.print(f"Loaded {len(df)} valid experiment rows")
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for the meta-predictor."""
    # One-hot encode model name
    dummies = pd.get_dummies(df["model"], prefix="model")
    df = pd.concat([df, dummies], axis=1)

    # Log-transform dataset size (energy scales non-linearly)
    df["log_n_rows"] = np.log1p(df["n_rows"])

    # Interaction: size × n_estimators (ensemble cost)
    df["ensemble_load"] = df["n_rows"] * df["n_estimators"].fillna(0)
    df["log_ensemble_load"] = np.log1p(df["ensemble_load"])

    return df

def get_feature_cols(df: pd.DataFrame):
    model_dummies = [c for c in df.columns if c.startswith("model_")]
    base_features = [
        "n_rows", "log_n_rows",
        "n_features", "n_informative",
        "n_estimators",
        "log_ensemble_load",
        "cpu_tdp_w",
    ]
    return base_features + model_dummies

# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(name, model, X_te, y_te) -> dict:
    preds = model.predict(X_te)
    mae  = mean_absolute_error(y_te, preds)
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2   = r2_score(y_te, preds)
    # MAPE (avoid division by zero)
    mask = y_te > 0
    mape = np.mean(np.abs((y_te[mask] - preds[mask]) / y_te[mask])) * 100
    console.print(f"  [bold]{name}[/bold]  MAE={mae:.6f}  RMSE={rmse:.6f}  R²={r2:.4f}  MAPE={mape:.1f}%")
    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_pct": mape}

# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_predicted_vs_actual(model, X_te, y_te, model_name: str):
    preds = model.predict(X_te)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_te, preds, alpha=0.6, s=30, color="#1D9E75")
    lo = min(y_te.min(), preds.min())
    hi = max(y_te.max(), preds.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="Perfect prediction")
    ax.set_xlabel("Actual kWh")
    ax.set_ylabel("Predicted kWh")
    ax.set_title(f"Meta-predictor: actual vs predicted ({model_name})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = f"plots/predicted_vs_actual_{model_name}.pdf"
    plt.savefig(path, dpi=300)
    plt.close()
    console.print(f"  Saved → [cyan]{path}[/cyan]")

def plot_feature_importance(model, feature_cols: list):
    if not hasattr(model, "feature_importances_"):
        return
    imp = pd.Series(model.feature_importances_, index=feature_cols)
    imp = imp.sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot(kind="barh", ax=ax, color="#534AB7")
    ax.set_xlabel("Feature importance")
    ax.set_title("Meta-predictor: top feature importances")
    plt.tight_layout()
    path = "plots/feature_importance.pdf"
    plt.savefig(path, dpi=300)
    plt.close()
    console.print(f"  Saved → [cyan]{path}[/cyan]")

def plot_residuals(model, X_te, y_te, model_name: str):
    preds = model.predict(X_te)
    residuals = y_te - preds
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(preds, residuals, alpha=0.5, s=25, color="#D85A30")
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_xlabel("Predicted kWh")
    ax.set_ylabel("Residual (actual − predicted)")
    ax.set_title(f"Residual plot — {model_name}")
    plt.tight_layout()
    path = f"plots/residuals_{model_name}.pdf"
    plt.savefig(path, dpi=300)
    plt.close()
    console.print(f"  Saved → [cyan]{path}[/cyan]")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    console.print("\n[bold green]GreenML — Meta-Predictor Training[/bold green]\n")

    df = load_data()
    df = engineer_features(df)

    FEATURES = get_feature_cols(df)
    TARGET = "kwh"

    # Use log-transformed target for better regression fit
    y_raw = df[TARGET].values
    y_log = np.log1p(y_raw)

    X = df[FEATURES].fillna(0).values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    # Back-transform for final evaluation
    y_te_raw = np.expm1(y_te)

    regressors = {
        "LinearRegression": LinearRegression(),
        "Ridge":            Ridge(alpha=1.0),
        "XGBoost":          XGBRegressor(
                                n_estimators=300,
                                learning_rate=0.05,
                                max_depth=5,
                                subsample=0.8,
                                random_state=42,
                                verbosity=0,
                            ),
    }

    console.print("[bold]Training meta-predictors:[/bold]")
    eval_results = []
    best_model, best_r2 = None, -999

    for name, reg in regressors.items():
        # 5-fold cross-validation on log-transformed target
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_r2 = cross_val_score(reg, X_tr, y_tr, cv=cv, scoring="r2")
        console.print(f"\n  {name} — CV R² = {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

        reg.fit(X_tr, y_tr)
        preds_log = reg.predict(X_te)
        preds_raw = np.expm1(preds_log)

        res = evaluate(name, type("P", (), {"predict": lambda s, X: np.expm1(reg.predict(X))})(),
                       X_te, y_te_raw)
        res["cv_r2_mean"] = round(cv_r2.mean(), 4)
        res["cv_r2_std"]  = round(cv_r2.std(), 4)
        eval_results.append(res)

        if cv_r2.mean() > best_r2:
            best_r2 = cv_r2.mean()
            best_model = (name, reg)

    # Save best model
    bname, breg = best_model
    joblib.dump(breg, f"models/meta_predictor_{bname}.pkl")
    console.print(f"\n[bold green]Best model: {bname}[/bold green] (CV R² = {best_r2:.4f})")
    console.print(f"Saved → models/meta_predictor_{bname}.pkl")

    # Save evaluation results
    eval_df = pd.DataFrame(eval_results)
    eval_df.to_csv("results/meta_predictor_eval.csv", index=False)

    # Save feature list for paper
    with open("results/feature_list.json", "w") as f:
        json.dump(FEATURES, f, indent=2)

    # Plots
    console.print("\n[bold]Generating plots:[/bold]")
    # Wrap best model so predict returns raw kWh
    class RawPredictor:
        def __init__(self, m): self.m = m
        def predict(self, X): return np.expm1(self.m.predict(X))

    raw_pred = RawPredictor(breg)
    plot_predicted_vs_actual(raw_pred, X_te, y_te_raw, bname)
    plot_feature_importance(breg, FEATURES)
    plot_residuals(raw_pred, X_te, y_te_raw, bname)

    # Summary table for paper (Table 2)
    console.print("\n[bold]Evaluation summary (for paper Table 2):[/bold]")
    tbl = Table(show_lines=True)
    tbl.add_column("Model")
    tbl.add_column("CV R² (mean ± std)", justify="right")
    tbl.add_column("MAE (kWh)", justify="right")
    tbl.add_column("RMSE (kWh)", justify="right")
    tbl.add_column("R² (test)", justify="right")
    tbl.add_column("MAPE %", justify="right")
    for r in eval_results:
        tbl.add_row(
            r["model"],
            f"{r['cv_r2_mean']:.4f} ± {r['cv_r2_std']:.4f}",
            f"{r['MAE']:.6f}",
            f"{r['RMSE']:.6f}",
            f"{r['R2']:.4f}",
            f"{r['MAPE_pct']:.1f}",
        )
    console.print(tbl)

    console.print("\nRun next: [bold]python3 03_generate_plots.py[/bold]")


if __name__ == "__main__":
    main()
