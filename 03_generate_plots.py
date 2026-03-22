"""
03_generate_plots.py
Generates all publication-ready figures for the paper.
Outputs PDFs to plots/ — import directly into LaTeX.
"""

import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from rich.console import Console

warnings.filterwarnings("ignore")
console = Console()
Path("plots").mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi":      150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

COLORS = {
    "RandomForest":       "#534AB7",
    "XGBoost":            "#D85A30",
    "SVM_RBF":            "#1D9E75",
    "KNN":                "#BA7517",
    "LogisticRegression": "#185FA5",
    "DecisionTree":       "#993556",
    "MLP":                "#888780",
    "NaiveBayes":         "#3B6D11",
}

def load():
    df = pd.read_csv("results/greenml_raw.csv")
    return df.dropna(subset=["kwh", "accuracy"])

# ── Figure 1: Mean kWh per model (bar chart) ──────────────────────────────────
def fig_energy_per_model(df):
    agg = df.groupby("model")["kwh"].mean().sort_values(ascending=False)
    err = df.groupby("model")["kwh"].std()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(
        agg.index,
        agg.values,
        yerr=err[agg.index].values,
        capsize=4,
        color=[COLORS.get(m, "#888780") for m in agg.index],
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 1, "ecolor": "gray"},
    )
    ax.set_ylabel("Mean energy consumption (kWh)")
    ax.set_xlabel("ML model")
    ax.set_title("RQ1: Energy consumption by model type")
    ax.set_xticklabels(agg.index, rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("plots/fig1_energy_per_model.pdf", bbox_inches="tight")
    plt.close()
    console.print("  Saved → plots/fig1_energy_per_model.pdf")

# ── Figure 2: Energy vs dataset size (line chart) ────────────────────────────
def fig_energy_vs_size(df):
    agg = df.groupby(["model", "n_rows"])["kwh"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    for model, grp in agg.groupby("model"):
        ax.plot(
            grp["n_rows"], grp["kwh"],
            marker="o", markersize=5,
            label=model,
            color=COLORS.get(model, "#888780"),
            linewidth=1.5,
        )

    ax.set_xlabel("Training dataset size (rows)")
    ax.set_ylabel("Mean energy consumption (kWh)")
    ax.set_title("RQ2: Energy vs. dataset size")
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig("plots/fig2_energy_vs_size.pdf", bbox_inches="tight")
    plt.close()
    console.print("  Saved → plots/fig2_energy_vs_size.pdf")

# ── Figure 3: Pareto frontier — accuracy vs energy ───────────────────────────
def fig_pareto(df):
    agg = df.groupby("model").agg(
        kwh=("kwh", "mean"),
        acc=("accuracy", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in agg.iterrows():
        ax.scatter(row["kwh"], row["acc"],
                   color=COLORS.get(row["model"], "#888780"),
                   s=80, zorder=5)
        ax.annotate(row["model"],
                    (row["kwh"], row["acc"]),
                    textcoords="offset points",
                    xytext=(7, 3),
                    fontsize=8)

    ax.set_xlabel("Mean energy (kWh)  ← lower is greener")
    ax.set_ylabel("Mean accuracy  ← higher is better")
    ax.set_title("Accuracy vs. energy — Pareto tradeoff (RQ1 + RQ3)")
    ax.set_xscale("log")

    # Pareto frontier
    pts = agg.sort_values("kwh")[["kwh", "acc"]].values
    pareto = [pts[0]]
    for pt in pts[1:]:
        if pt[1] >= pareto[-1][1]:
            pareto.append(pt)
    px, py = zip(*pareto)
    ax.step(px, py, where="post", color="black", lw=1, ls="--",
            alpha=0.5, label="Pareto frontier")
    ax.legend(frameon=False)

    plt.tight_layout()
    plt.savefig("plots/fig3_pareto.pdf", bbox_inches="tight")
    plt.close()
    console.print("  Saved → plots/fig3_pareto.pdf")

# ── Figure 4: Training time vs energy (correlation check) ────────────────────
def fig_time_vs_energy(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, grp in df.groupby("model"):
        ax.scatter(
            grp["train_time_s"], grp["kwh"],
            color=COLORS.get(model, "#888780"),
            alpha=0.5, s=20, label=model,
        )

    ax.set_xlabel("Training time (s)")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("Training time vs. energy consumption")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    plt.tight_layout()
    plt.savefig("plots/fig4_time_vs_energy.pdf", bbox_inches="tight")
    plt.close()
    console.print("  Saved → plots/fig4_time_vs_energy.pdf")

# ── Figure 5: Heatmap — model × dataset size mean kWh ────────────────────────
def fig_heatmap(df):
    pivot = df.groupby(["model", "n_rows"])["kwh"].mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        fmt=".2e",
        annot=True,
        annot_kws={"size": 7},
        linewidths=0.4,
        cbar_kws={"label": "Mean kWh"},
    )
    ax.set_title("Energy heatmap: model × dataset size")
    ax.set_xlabel("Dataset size (rows)")
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.savefig("plots/fig5_heatmap.pdf", bbox_inches="tight")
    plt.close()
    console.print("  Saved → plots/fig5_heatmap.pdf")

# ── Table 1: Descriptive stats (for LaTeX) ────────────────────────────────────
def table_descriptive(df):
    tbl = df.groupby("model").agg(
        n_runs=("kwh", "count"),
        mean_kwh=("kwh", "mean"),
        std_kwh=("kwh", "std"),
        min_kwh=("kwh", "min"),
        max_kwh=("kwh", "max"),
        mean_acc=("accuracy", "mean"),
        mean_time=("train_time_s", "mean"),
    ).round(8)
    tbl.to_csv("results/table1_descriptive.csv")

    # Also generate LaTeX snippet
    latex = tbl[["mean_kwh", "std_kwh", "mean_acc", "mean_time"]].to_latex(
        float_format="%.2e",
        caption="Descriptive statistics per model (mean over all dataset sizes and repeats)",
        label="tab:descriptive",
    )
    Path("paper_assets/table1.tex").write_text(latex)
    console.print("  Saved → results/table1_descriptive.csv")
    console.print("  Saved → paper_assets/table1.tex")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    console.print("\n[bold green]GreenML — Plot Generator[/bold green]\n")
    Path("paper_assets").mkdir(exist_ok=True)

    df = load()
    console.print(f"Loaded {len(df)} rows\n")

    console.print("[bold]Generating figures:[/bold]")
    fig_energy_per_model(df)
    fig_energy_vs_size(df)
    fig_pareto(df)
    fig_time_vs_energy(df)
    fig_heatmap(df)
    table_descriptive(df)

    console.print("\n[bold green]All figures saved to plots/[/bold green]")
    console.print("Ready to import into LaTeX with \\includegraphics{plots/fig1_...pdf}")
    console.print("\nRun next: [bold]python3 04_sanity_check.py[/bold]")


if __name__ == "__main__":
    main()
