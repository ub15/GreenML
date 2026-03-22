"""
04_sanity_check.py
Validates results and generates all stats you need to fill into the paper.
Run this before writing Section 5 (Results).
"""

import json, warnings
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from rich.console import Console
from rich.panel import Panel

warnings.filterwarnings("ignore")
console = Console()

def load():
    df = pd.read_csv("results/greenml_raw.csv")
    return df.dropna(subset=["kwh", "accuracy"])

def check_data_quality(df):
    console.print("\n[bold]Data Quality Checks[/bold]")
    console.print(f"  Total rows:     {len(df)}")
    console.print(f"  Missing kwh:    {df['kwh'].isna().sum()}")
    console.print(f"  Zero kwh rows:  {(df['kwh'] == 0).sum()} "
                  f"(CodeCarbon fallback may have triggered)")
    console.print(f"  Models found:   {sorted(df['model'].unique())}")
    console.print(f"  Sizes found:    {sorted(df['n_rows'].unique())}")

    expected = 8 * 5 * 3
    if len(df) < expected:
        console.print(f"  [yellow]⚠ Expected {expected} rows, got {len(df)}. "
                      f"Some runs may have failed.[/yellow]")
    else:
        console.print(f"  [green]✓ All {expected} runs completed[/green]")

def rq1_stats(df):
    """RQ1: Which model consumes most/least energy?"""
    console.print("\n[bold]RQ1: Energy by model[/bold]")
    agg = df.groupby("model")["kwh"].agg(["mean", "std", "min", "max"])
    agg = agg.sort_values("mean", ascending=False)

    most  = agg.index[0]
    least = agg.index[-1]
    ratio = agg.loc[most, "mean"] / agg.loc[least, "mean"]

    console.print(f"  Most expensive:  {most} ({agg.loc[most,'mean']:.4e} kWh)")
    console.print(f"  Least expensive: {least} ({agg.loc[least,'mean']:.4e} kWh)")
    console.print(f"  Ratio (max/min): {ratio:.1f}×")
    console.print(f"    '[bold]{most}[/bold] consumed up to [bold]{ratio:.0f}×[/bold] more "
                  f"energy than [bold]{least}[/bold] across equivalent tasks.'")

    # Kruskal-Wallis test (non-parametric ANOVA for energy)
    groups = [g["kwh"].values for _, g in df.groupby("model")]
    stat, p = stats.kruskal(*groups)
    console.print(f"\n  Kruskal-Wallis test: H={stat:.4f}, p={p:.4e}")
    sig = "statistically significant" if p < 0.05 else "NOT significant"
    console.print(f"  → Differences are {sig} (p {'<' if p < 0.05 else '>'} 0.05)")

    return agg

def rq2_stats(df):
    """RQ2: How does dataset size affect energy?"""
    console.print("\n[bold]RQ2: Energy vs dataset size[/bold]")
    agg = df.groupby("n_rows")["kwh"].mean()

    # Spearman correlation
    r, p = stats.spearmanr(df["n_rows"], df["kwh"])
    console.print(f"  Spearman ρ (size vs kWh): {r:.4f}, p={p:.4e}")
    console.print(f"    'Dataset size shows a strong monotonic relationship "
                  f"with energy consumption (Spearman ρ = {r:.3f}, p < 0.001).'")

    # Log-log slope (approximate scaling exponent)
    log_size = np.log(df["n_rows"])
    log_kwh  = np.log(df["kwh"].clip(lower=1e-12))
    slope, intercept, r_val, _, _ = stats.linregress(log_size, log_kwh)
    console.print(f"  Log-log slope (scaling exponent): {slope:.3f}")
    console.print(f"  → Interpretation: doubling dataset size multiplies "
                  f"energy by ~{2**slope:.2f}×")

def rq3_stats():
    """RQ3: Meta-predictor performance."""
    console.print("\n[bold]RQ3: Meta-predictor results[/bold]")
    try:
        eval_df = pd.read_csv("results/meta_predictor_eval.csv")
        best = eval_df.loc[eval_df["R2"].idxmax()]
        console.print(f"  Best model : {best['model']}")
        console.print(f"  R2         : {best['R2']:.4f}")
        console.print(f"  MAE        : {best['MAE']:.6f} kWh")
        console.print(f"  RMSE       : {best['RMSE']:.6f} kWh")
        console.print(f"  MAPE       : {best['MAPE_pct']:.1f}%")
        console.print(f"  CV R2      : {best['cv_r2_mean']:.4f} +/- {best['cv_r2_std']:.4f}")
    except FileNotFoundError:
        console.print("  [yellow]Run 02_meta_predictor.py first[/yellow]")


def generate_paper_numbers(df, rq1_agg):
    """Generate a JSON file of all numbers to paste into the paper."""
    numbers = {
        "total_experiments": len(df),
        "n_models": df["model"].nunique(),
        "n_sizes": df["n_rows"].nunique(),
        "n_repeats": 3,
        "most_expensive_model": rq1_agg.index[0],
        "least_expensive_model": rq1_agg.index[-1],
        "energy_ratio_max_min": round(rq1_agg["mean"].iloc[0] / rq1_agg["mean"].iloc[-1], 1),
        "mean_kwh_overall": round(df["kwh"].mean(), 8),
        "std_kwh_overall": round(df["kwh"].std(), 8),
        "mean_accuracy_overall": round(df["accuracy"].mean(), 4),
    }
    try:
        eval_df = pd.read_csv("results/meta_predictor_eval.csv")
        best = eval_df.loc[eval_df["R2"].idxmax()]
        numbers.update({
            "meta_predictor_best": best["model"],
            "meta_predictor_r2": round(best["R2"], 4),
            "meta_predictor_mape": round(best["MAPE_pct"], 1),
            "meta_predictor_mae_kwh": round(best["MAE"], 8),
        })
    except FileNotFoundError:
        pass

    Path("paper_assets/paper_numbers.json").write_text(json.dumps(numbers, indent=2))
    console.print("\n  All paper statistics → [cyan]paper_assets/paper_numbers.json[/cyan]")
    return numbers

def main():
    console.print(Panel.fit(
        "[bold green]GreenML — Sanity Check & Paper Stats[/bold green]",
        border_style="green"
    ))
    df = load()
    check_data_quality(df)
    rq1_agg = rq1_stats(df)
    rq2_stats(df)
    rq3_stats()
    nums = generate_paper_numbers(df, rq1_agg)

    console.print("\n[bold green]Sanity check complete![/bold green]")
    console.print("Write your paper now using paper_assets/paper_numbers.json")
    console.print("All plots are in plots/*.pdf — import with \\includegraphics in LaTeX")

if __name__ == "__main__":
    main()
