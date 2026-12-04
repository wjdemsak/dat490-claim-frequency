"""Figures for the final results: test performance, decile and regional calibration, permutation importance."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
TEAL, ORANGE, SLATE, INK, GREY = "#1b7a8c", "#e07b39", "#6c8ea0", "#22313a", "#9aa5ad"
MODELS = ["Poisson GLM", "Random forest", "Poisson gradient boosting"]
SHORT = {"Poisson GLM": "GLM", "Random forest": "Random forest", "Poisson gradient boosting": "Gradient boosting"}
FS = [("FS1", "No Region", ORANGE), ("FS2", "Region", TEAL), ("FS3", "Commuting + income", SLATE)]
MCOL = {"Poisson GLM": ORANGE, "Random forest": SLATE, "Poisson gradient boosting": TEAL}
LABEL = {"DrivAge": "Driver age", "VehBrand": "Vehicle brand", "VehAge": "Vehicle age", "VehGas": "Fuel",
         "VehPower": "Vehicle power", "DrivAge + BonusMalus (together)": "Driver age + BonusMalus (together)"}
REGION = {"Ile-de-France": "Île-de-France", "Rhone-Alpes": "Rhône-Alpes", "Midi-Pyrenees": "Midi-Pyrénées",
          "Provence-Alpes-Cotes-D'Azur": "Provence-Alpes-Côte d'Azur", "Franche-Comte": "Franche-Comté"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#55606a", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def fig_performance() -> None:
    p = pd.read_csv(TAB / "final_test_performance.csv")
    p = p[p["feature_set"].ne("-")]
    bench_cv = pd.read_csv(TAB / "cv_model_comparison.csv")["benchmark_deviance"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    w = 0.26
    for j, (fs, lab, col) in enumerate(FS):
        xs = np.arange(3) + (j - 1) * w
        test = [p.query("model == @m and feature_set == @fs")["test_reduction_pct"].iloc[0] for m in MODELS]
        cvr = [100 * (1 - p.query("model == @m and feature_set == @fs")["cv_deviance"].iloc[0] / bench_cv) for m in MODELS]
        ax.bar(xs, test, width=w * 0.92, color=col, label=f"{lab} (test)")
        ax.scatter(xs, cvr, marker="_", s=260, color=INK, linewidths=2, zorder=3, label="Cross-validation" if j == 0 else None)
        for x, v in zip(xs, test):
            ax.text(x, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([SHORT[m] for m in MODELS])
    ax.set_ylabel("Deviance reduction vs constant rate (%)")
    ax.set_ylim(0, max(p["test_reduction_pct"].max(), 7) * 1.2)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_title("Held-out test performance (bars) and cross-validation (dashes)")
    fig.tight_layout()
    fig.savefig(FIG / "final_fig_performance.png")
    plt.close(fig)


def fig_deciles() -> None:
    d = pd.read_csv(TAB / "final_test_calibration_deciles.csv")
    d = d[d["feature_set"].eq("FS2")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
    ax = axes[0]
    for k, m in enumerate(MODELS):
        s = d[d["model"].eq(m)].sort_values("decile")
        x = s["decile"] + (k - 1) * 0.18
        ax.errorbar(x, s["o_p"], yerr=[s["o_p"] - s["o_p_lo"], s["o_p_hi"] - s["o_p"]], fmt="o-", ms=3.5, lw=1.2,
                    capsize=0, color=MCOL[m], label=SHORT[m])
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted-risk decile (boundaries from training out-of-fold predictions)")
    ax.set_ylabel("Observed / predicted claims")
    ax.set_title("(a) Calibration by risk decile, Region models")
    ax = axes[1]
    for m in MODELS:
        s = d[d["model"].eq(m)].sort_values("decile")
        ax.plot(s["pred_rate_100py"], s["obs_rate_100py"], "o-", ms=3.5, lw=1.2, color=MCOL[m], label=SHORT[m])
    lim = [0, d[["pred_rate_100py", "obs_rate_100py"]].to_numpy().max() * 1.08]
    ax.plot(lim, lim, ls="--", color=GREY, lw=1)
    ax.set_xlabel("Predicted claims / 100 policy-years")
    ax.set_ylabel("Observed claims / 100 policy-years")
    ax.set_title("(b) Observed vs predicted frequency by decile")
    ax.legend(fontsize=9, loc="upper left")                      # legend here: panel (a) has no free corner
    fig.tight_layout()
    fig.savefig(FIG / "final_fig_calibration_deciles.png")
    plt.close(fig)


def fig_regions(model: str) -> None:
    r = pd.read_csv(TAB / "final_test_calibration_regions.csv")
    a = r[(r["model"] == model) & (r["feature_set"] == "FS2")].sort_values("policy_years")
    b = r[(r["model"] == model) & (r["feature_set"] == "FS1")].set_index("Region").loc[a["Region"]]
    c = r[(r["model"] == model) & (r["feature_set"] == "FS3")].set_index("Region").loc[a["Region"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.6), gridspec_kw={"width_ratios": [1.6, 0.5]})
    ax = axes[0]
    y = np.arange(len(a))
    ax.errorbar(a["o_p"], y, xerr=[a["o_p"] - a["o_p_lo"], a["o_p_hi"] - a["o_p"]], fmt="o", ms=4, lw=1, capsize=0,
                color=TEAL, label="Region (main)")
    ax.plot(b["o_p"], y + 0.18, "x", color=ORANGE, ms=5, label="No Region")
    ax.plot(c["o_p"], y - 0.18, "d", color=SLATE, ms=4, label="Commuting + income")
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.5, 2, 3]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.set_xlim(0.38, 3.1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{REGION.get(n, n)} ({int(o)})" for n, o in zip(a["Region"], a["observed"])], fontsize=8.5)
    ax.set_xlabel("Observed / predicted test claims\n(log scale; above 1 = under-prediction)")
    ax.set_title(f"(a) Regional calibration, {SHORT[model].lower()}")
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[1]
    ax.barh(y, a["policy_years"] / 1000, color="#b9cdd3")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Test exposure\n(thousand policy-years)")
    ax.set_title("(b) Support")
    fig.tight_layout()
    fig.savefig(FIG / "final_fig_regions.png")
    plt.close(fig)


def fig_importance() -> None:
    imp = pd.read_csv(TAB / "cv_permutation_importance.csv")
    single = [f for f in imp["feature"].unique() if "together" not in f]
    order = (imp[imp["model"].eq("Poisson gradient boosting") & imp["feature"].isin(single)]
             .sort_values("mean_increase_pct")["feature"].tolist())
    pairs = [f for f in imp["feature"].unique() if "together" in f]
    feats = pairs + order
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    h = 0.26
    for k, m in enumerate(MODELS):
        s = imp[imp["model"].eq(m)].set_index("feature").loc[feats]
        y = np.arange(len(feats)) + (k - 1) * h
        ax.barh(y, s["mean_increase_pct"], height=h * 0.92, xerr=s["sd_increase_pct"], color=MCOL[m], label=SHORT[m],
                error_kw={"lw": 0.7, "ecolor": "#555"})
    ax.axhline(len(pairs) - 0.5, color=GREY, lw=0.8, ls="--")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([LABEL.get(x, x) for x in feats], fontsize=9.5)
    ax.set_xlabel("Increase in validation deviance when shuffled (%)\nmean ± SD over 5 folds")
    ax.set_title("Validation-based permutation importance (Region models)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=8, loc="center right")   # same top-to-bottom order as the bars
    fig.tight_layout()
    fig.savefig(FIG / "final_fig_importance.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_performance()
    fig_deciles()
    # regional figure for the model family selected by cross-validation (not by test deviance)
    best = pd.read_csv(TAB / "cv_model_comparison.csv").sort_values("cv_deviance").iloc[0]
    fig_regions(best["model"])
    fig_importance()
    print("final figures written; regional figure for", best["model"])


if __name__ == "__main__":
    main()
