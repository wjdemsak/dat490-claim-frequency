"""Figures from the training data and cross-validation: regional context, GLM curves, rate ratios, CV comparisons.
The final test-set figures are in 14_final_figures.py. The GLM test figure from the Nov 1 progress report needs --with-test.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
DATA = ROOT / "data" / "processed" / "modeling_data.csv.gz"
TEAL, ORANGE, GREY, INK = "#1b7a8c", "#e07b39", "#9aa5ad", "#22313a"
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#55606a", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 150, "savefig.bbox": "tight"})


SHORT = {"Ile-de-France": "IdF", "Provence-Alpes-Cotes-D'Azur": "PACA", "Rhone-Alpes": "Rh-Alpes", "Corse": "Corse",
         "Centre": "Centre", "Bretagne": "Bretagne", "Limousin": "Limousin", "Nord-Pas-de-Calais": "Nord-PdC",
         "Poitou-Charentes": "Poitou-Ch.", "Alsace": "Alsace", "Midi-Pyrenees": "Midi-Pyr."}


def fig_regional_context() -> None:
    r = pd.read_csv(TAB / "data_region_train_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
    size = 600 * r["policy_years"] / r["policy_years"].max() + 15
    pooled = 100 * r["claims"].sum() / r["policy_years"].sum()          # pooled training rate per 100 policy-years
    for ax, x, lab in ((axes[0], 100 * r["car_commute_share_2012"], "Car-commuting share, 2012 (%)\nINSEE NAV2A"),
                       (axes[1], r["income_2012_eur_per_inh"] / 1000,
                        "Net disposable income, 2012\n(EUR 1,000 per inhabitant), Eurostat")):
        ax.scatter(x, r["claims_per_100_py"], s=size, color=TEAL, alpha=0.55, edgecolor="white", linewidth=0.8)
        for xi, yi, name in zip(x, r["claims_per_100_py"], r["Region"]):
            if name in SHORT:
                off = {"Bretagne": (5, -10), "Poitou-Charentes": (5, 5), "Corse": (5, 2)}.get(name, (4, 3))
                ax.annotate(SHORT[name], (xi, yi), xytext=off, textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_xlabel(lab, fontsize=9)
        ax.axhline(pooled, color=ORANGE, ls="--", lw=1)
    axes[0].set_ylabel("Crude claims / 100 policy-years")
    axes[0].set_title("Claim rate vs car commuting")
    axes[1].set_title("Claim rate vs household income")
    fig.savefig(FIG / "fig1_regional_context.png")
    plt.close(fig)


def crude_age_ratio(df: pd.DataFrame) -> pd.DataFrame:
    bins = [17, 24, 34, 44, 54, 64, 74, 100]
    lab = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
    b = pd.cut(df["DrivAge"], bins=bins, labels=lab)
    g = df.groupby(b, observed=True).agg(c=("ClaimNb", "sum"), e=("Exposure", "sum"), a=("DrivAge", "mean"))
    g["rate"] = g["c"] / g["e"]
    g["ratio"] = g["rate"] / g.loc["45-54", "rate"]
    return g


def fig_curves() -> None:
    df = pd.read_csv(DATA, usecols=["partition", "DrivAge", "ClaimNb", "Exposure"])
    tr = df[df["partition"].eq("train")]
    d = pd.read_csv(TAB / "glm_curve_drivage.csv")
    nb = pd.read_csv(TAB / "glm_curve_drivage_no_bonusmalus.csv")
    v = pd.read_csv(TAB / "glm_curve_vehage.csv")
    vb = pd.read_csv(TAB / "glm_vehage_bands.csv")
    b = pd.read_csv(TAB / "glm_curve_bonusmalus.csv")
    b = b[b["BonusMalus"] <= 125]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    ax = axes[0]
    ax.fill_between(nb["DrivAge"], nb["lo"], nb["hi"], color=INK, alpha=0.10, lw=0)
    ax.plot(nb["DrivAge"], nb["rate_ratio_no_bm"], color=INK, lw=1.3, ls="--", label="GLM without BonusMalus")
    ax.fill_between(d["DrivAge"], d["lo"], d["hi"], color=TEAL, alpha=0.18, lw=0)
    ax.plot(d["DrivAge"], d["rate_ratio"], color=TEAL, lw=2, label="Main GLM (same BonusMalus)")
    cr = crude_age_ratio(tr)
    ax.scatter(cr["a"], cr["ratio"], color=ORANGE, s=22, zorder=3, label="Crude: band rate / 45-54 rate")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.5", "1", "2", "4"])
    ax.set_title("(a) Driver age (ref. age 45)")
    ax.set_xlabel("Driver age (years)")
    ax.set_ylabel("Rate ratio (log scale)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax = axes[1]
    ax.fill_between(b["BonusMalus"], b["lo"], b["hi"], color=TEAL, alpha=0.18, lw=0)
    ax.plot(b["BonusMalus"], b["rate_ratio"], color=TEAL, lw=2)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.axvspan(100, 125, color=GREY, alpha=0.12, lw=0)
    ax.text(101, ax.get_ylim()[1] * 0.92, "~1% of\nexposure", fontsize=7, color="#55606a", va="top")
    ax.set_title("(b) Bonus-malus (ref. 50)")
    ax.set_xlabel("Bonus-malus level (log-linear term)")
    ax = axes[2]
    v = v[v["VehAge"] <= 20]
    ax.fill_between(v["VehAge"], v["lo"], v["hi"], color=TEAL, alpha=0.18, lw=0)
    ax.plot(v["VehAge"], v["rate_ratio"], color=TEAL, lw=2, label="Spline (3 knots)")
    mid = {"0": 0, "1": 1, "2": 2, "3-4": 3.5, "5-6": 5.5, "7-9": 8, "10-12": 11, "13-15": 14, "16-19": 17.5,
           "20-24": 22, "25-29": 27, "30+": 31}
    vb = vb[vb["band"].isin(list(mid)[:-1])]
    x = vb["band"].map(mid)
    ax.errorbar(x, vb["rate_ratio"], yerr=[vb["rate_ratio"] - vb["lo"], vb["hi"] - vb["rate_ratio"]], fmt="o", ms=3.5,
                color=ORANGE, lw=1, capsize=0, label="Age bands (ref. 5-6)")
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_title("(c) Vehicle age (ref. 5)")
    ax.set_xlabel("Vehicle age (years)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_adjusted_curves.png")
    plt.close(fig)


def fig_rate_ratios() -> None:
    c = pd.read_csv(TAB / "glm_fs2_coefficients.csv")
    import json
    ref = json.loads((ROOT / "outputs" / "models" / "glm_summary.json").read_text())["FS2"]["reference_levels"]
    groups = ["Area", "VehGas", "VehPower", "VehBrand"]
    rows = []
    for g in groups:
        sub = c[c["term"].str.startswith(g + "[")].copy()
        sub["level"] = sub["term"].str.extract(r"\[(.*)\]")[0]
        if g in ("VehPower", "VehBrand"):
            sub = sub.assign(_o=sub["level"].str.extract(r"(\d+)")[0].astype(int)).sort_values("_o")
        rows.append((f"{g} (ref. {ref[g]})", None))
        rows += [(f"   {lv}", r) for lv, r in zip(sub["level"], sub.itertuples())]
    fig, ax = plt.subplots(figsize=(5.6, 0.19 * len(rows) + 0.8))
    for i, (lab, r) in enumerate(rows):
        y = len(rows) - i
        if r is None:
            ax.text(0.505, y, lab, fontsize=8, fontweight="bold", va="center", transform=ax.get_yaxis_transform())
            continue
        ax.plot([r.rr_lo, r.rr_hi], [y, y], color=TEAL, lw=1.4)
        ax.plot(r.rate_ratio, y, "o", color=TEAL, ms=3.5)
    ax.axvline(1, color=ORANGE, ls="--", lw=1)
    ax.set_yticks([len(rows) - i for i, (lab, r) in enumerate(rows) if r is not None])
    ax.set_yticklabels([lab.strip() for lab, r in rows if r is not None], fontsize=7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.6, 0.8, 1.0, 1.25, 1.5]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(["0.6", "0.8", "1", "1.25", "1.5"])
    ax.set_xlabel("Adjusted rate ratio vs reference (log scale, 95% CI)")
    ax.set_title("Categorical predictors, main GLM")
    fig.savefig(FIG / "fig3_rate_ratios.png")
    plt.close(fig)


def fig_calibration() -> None:
    dec = pd.read_csv(TAB / "glm_calibration_deciles_all_fs.csv")
    reg = pd.read_csv(TAB / "glm_calibration_regions_all_fs.csv")
    style = {"FS1": (ORANGE, "x", "No Region (FS1)"), "FS3": (TEAL, "D", "Commuting + income (FS3)"),
             "FS2": (GREY, "o", "Region indicators (FS2) - ~1 by construction")}
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1, 1.25, 0.45]})
    ax = axes[0]
    for fs in ("FS1", "FS2", "FS3"):
        d = dec[dec["feature_set"].eq(fs)]
        c, m, lab = style[fs]
        ax.plot(d["decile"], d["o_p"], marker=m, color=c, ms=4, lw=1.2, label=lab.split(" - ")[0])
    ax.axhline(1, color=INK, lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Predicted-risk decile (out-of-fold, exposure-weighted)")
    ax.set_ylabel("Observed / predicted claims")
    ax.set_title("Calibration by risk decile")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    order = (reg[reg["feature_set"].eq("FS2")].sort_values("policy_years")["Region"].tolist())
    y = {r: i for i, r in enumerate(order)}
    ax = axes[1]
    for fs in ("FS2", "FS1", "FS3"):
        d = reg[reg["feature_set"].eq(fs)]
        c, m, lab = style[fs]
        yy = d["Region"].map(y) + {"FS1": 0.18, "FS2": 0.0, "FS3": -0.18}[fs]
        if fs == "FS3":
            ax.errorbar(d["o_p"], yy, xerr=[d["o_p"] - d["o_p_lo"], d["o_p_hi"] - d["o_p"]], fmt="none",
                        ecolor=TEAL, alpha=0.35, lw=1)
        ax.plot(d["o_p"], yy, m, color=c, ms=4 if fs != "FS2" else 3, label=lab, alpha=1 if fs != "FS2" else 0.8)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    ax.set_xlabel("Observed / predicted claims (>1 = under-prediction)")
    ax.set_title("Calibration by region (sorted by exposure)")
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=1)
    ax = axes[2]
    ex = reg[reg["feature_set"].eq("FS2")].set_index("Region").loc[order, "policy_years"] / 1000
    ax.barh(range(len(order)), ex, color="#b9cdd3")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([])
    ax.set_xlabel("Training exposure\n(thousand policy-years)")
    ax.set_title("Support")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_calibration.png")
    plt.close(fig)


# CV deviance reduction vs the constant rate for the three GLM versions (7 knots), pooled and per fold
def fig_cv_folds() -> None:
    f = pd.read_csv(TAB / "glm_cv_folds.csv")
    f = f[f["drivage_knots"].eq(7)].pivot_table(index="fold", columns="feature_set", values=["deviance", "benchmark_deviance"])
    pooled = pd.read_csv(TAB / "glm_cv_summary.csv").query("drivage_knots == 7").set_index("feature_set")
    order = [("FS1", "Without Region", ORANGE), ("FS3", "Commuting + income", "#6c8ea0"), ("FS2", "With Region", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    vals = [pooled.loc[fs, "deviance_reduction_pct"] for fs, _, _ in order]
    ax.barh(range(3), vals, color=[c for _, _, c in order], height=0.55)
    for i, val in enumerate(vals):
        ax.text(val + 0.05, i, f"{val:.2f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels([lab for _, lab, _ in order], fontsize=8.5)
    ax.set_xlim(0, 5.4)
    ax.set_xlabel("Deviance reduction vs constant rate (%)")
    ax.set_title("(a) Pooled cross-validation")
    ax = axes[1]
    bench = f["benchmark_deviance"]["FS1"]
    for i, (fs, lab, col) in enumerate(order[1:]):
        gain = 100 * (f["deviance"]["FS1"] - f["deviance"][fs]) / bench        # % of the benchmark, per fold
        ax.scatter(gain, np.full(len(gain), i) + np.linspace(-0.1, 0.1, len(gain)), color=col, s=22,
                   label="One CV fold" if i == 1 else None)
        ax.plot([gain.mean(), gain.mean()], [i - 0.25, i + 0.25], color=col, lw=2.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(2))
    ax.set_yticklabels([lab for _, lab, _ in order[1:]], fontsize=8.5)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Extra reduction over 'Without Region', same fold (percentage points)")
    ax.set_title("(b) Fold-by-fold comparison")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_cv_folds.png")
    plt.close(fig)


# CV results: 3 models x 3 feature sets
def fig_cv_models() -> None:
    c = pd.read_csv(TAB / "cv_model_comparison.csv")
    models = ["Poisson GLM", "Random forest", "Poisson gradient boosting"]
    sets = [("FS1", "No Region", ORANGE), ("FS2", "Region", TEAL), ("FS3", "Commuting + income", "#6c8ea0")]
    best = c.loc[c["cv_deviance"].idxmin()]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    w = 0.26
    for j, (fs, lab, col) in enumerate(sets):
        vals = [c.query("model == @m and feature_set == @fs")["reduction_pct"].iloc[0] for m in models]
        xs = np.arange(len(models)) + (j - 1) * w
        bars = ax.bar(xs, vals, width=w * 0.92, color=col, label=lab)
        for x, v, m in zip(xs, vals, models):
            is_best = m == best["model"] and fs == best["feature_set"]
            ax.text(x, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold" if is_best else "normal")
        for bar, m in zip(bars, models):
            if m == best["model"] and fs == best["feature_set"]:
                bar.set_edgecolor(INK)
                bar.set_linewidth(1.4)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel("Deviance reduction vs constant rate (%)")
    ax.set_ylim(0, c["reduction_pct"].max() * 1.18)
    ax.set_title("Five-fold cross-validation (training data only)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_cv_models.png")
    plt.close(fig)


# test-set calibration of the locked GLM, from the tables 09_glm_test.py wrote
def fig_test_calibration() -> None:
    dec = pd.read_csv(TAB / "test_glm_calibration_deciles.csv")
    reg = pd.read_csv(TAB / "test_glm_calibration_regions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    d2 = dec[dec["feature_set"].eq("FS2")]
    ax.errorbar(d2["pred_rate_100py"], d2["obs_rate_100py"],
                yerr=[d2["obs_rate_100py"] * (1 - d2["o_p_lo"] / d2["o_p"]), d2["obs_rate_100py"] * (d2["o_p_hi"] / d2["o_p"] - 1)],
                fmt="o-", color=TEAL, ms=4, lw=1.3, capsize=0)
    lim = [0, max(d2["pred_rate_100py"].max(), d2["obs_rate_100py"].max()) * 1.1]
    ax.plot(lim, lim, color=ORANGE, ls="--", lw=1)
    for r in d2.itertuples():
        if r.decile in (1, 5, 9, 10):
            ax.annotate(f"decile {r.decile}", (r.pred_rate_100py, r.obs_rate_100py), xytext=(6, -10),
                        textcoords="offset points", fontsize=7)
    ax.set_xlabel("Predicted claims / 100 policy-years")
    ax.set_ylabel("Observed claims / 100 policy-years")
    ax.set_title("Test set: calibration by risk decile")
    ax = axes[1]
    r2 = reg[reg["feature_set"].eq("FS2")].sort_values("policy_years")
    r1 = reg[reg["feature_set"].eq("FS1")].set_index("Region").loc[r2["Region"]]
    y = np.arange(len(r2))
    ax.errorbar(r2["o_p"], y, xerr=[r2["o_p"] - r2["o_p_lo"], r2["o_p_hi"] - r2["o_p"]], fmt="o", color=TEAL, ms=4, lw=1,
                capsize=0, label="With Region (main model)")
    ax.plot(r1["o_p"], y, "x", color=ORANGE, ms=5, label="Without Region")
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.5, 2, 3]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.set_xlim(0.35, 3.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} ({int(o)})" for n, o in zip(r2["Region"], r2["observed"])], fontsize=7)
    ax.set_xlabel("Observed / predicted claims, log scale (>1 = under-prediction)")
    ax.set_title("Test set: calibration by region")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_test_calibration.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_regional_context()
    fig_curves()
    fig_rate_ratios()
    fig_calibration()
    fig_cv_folds()
    if (TAB / "cv_model_comparison.csv").exists():
        fig_cv_models()
    import sys
    if "--with-test" in sys.argv:          # only needed for the Nov 1 progress report
        fig_test_calibration()
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
