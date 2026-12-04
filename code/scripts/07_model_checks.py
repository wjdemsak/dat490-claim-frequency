"""Extra checks on the main GLM (training data only):
fold-paired comparisons, Density and Area together, the dispersion, out-of-fold calibration and the regional measures.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
spec = importlib.util.spec_from_file_location("glm", ROOT / "scripts" / "03_glm.py")
glm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(glm)


# feature sets and knot counts compared fold by fold (one-sample t-test on the 5 per-fold differences)
def paired() -> pd.DataFrame:
    f = pd.read_csv(TAB / "glm_cv_folds.csv").pivot_table(index="fold", columns=["feature_set", "drivage_knots"], values="deviance")
    rows = []
    for a, b in ((("FS2", 7), ("FS1", 7)), (("FS3", 7), ("FS1", 7)), (("FS2", 7), ("FS3", 7)),
                 (("FS2", 7), ("FS2", 5)), (("FS2", 7), ("FS2", 3))):
        d = f[a] - f[b]
        t = stats.ttest_1samp(d, 0.0)
        rows.append({"comparison": f"{a[0]} k{a[1]} - {b[0]} k{b[1]}", "mean_diff": d.mean(), "sd_diff": d.std(),
                     "folds_better": int((d < 0).sum()), "t": t.statistic, "p_two_sided": t.pvalue,
                     "per_fold": " ".join(f"{x:+.2e}" for x in d)})
    return pd.DataFrame(rows)


def ob_table(tr, by, name):
    g = tr.groupby(by, observed=True).agg(records=("IDpol", "size"), policy_years=("Exposure", "sum"),
                                          observed=("ClaimNb", "sum"), predicted=("pred", "sum"))
    g["o_p"] = g["observed"] / g["predicted"]
    g.index.name = name
    return g.reset_index()


def main() -> None:
    out = {}
    pc = paired()
    pc.to_csv(TAB / "glm_cv_paired_comparisons.csv", index=False)
    print(pc.round(6).to_string(index=False))

    df = pd.read_csv(glm.DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    summ = json.loads((MOD / "glm_summary.json").read_text())
    phi = summ["FS2"]["pearson_dispersion"]

    # Density and Area together, since Area is just a banded Density (quasi-Wald test with the covariance
    # saved by 03_glm.py, and the combined rate-ratio profile)
    names = json.loads((MOD / "glm_fs2_terms.json").read_text())
    beta, V = np.load(MOD / "glm_fs2_params.npy"), np.load(MOD / "glm_fs2_cov_quasi.npy")
    idx = [i for i, n in enumerate(names) if n == "log_Density" or n.startswith("Area[")]
    b, Vs = beta[idx], V[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(Vs, b))
    out["density_area_joint"] = {"terms": [names[i] for i in idx], "quasi_wald_chi2": w, "df": len(idx),
                                 "p": float(stats.chi2.sf(w, len(idx)))}
    area_of = lambda dens: "A" if dens <= 50 else "B" if dens <= 100 else "C" if dens <= 500 else "D" if dens <= 2000 \
        else "E" if dens <= 10000 else "F"  # training ranges; boundary values checked below
    rng = tr.groupby("Area")["Density"].agg(["min", "max"])
    out["area_density_ranges"] = rng.to_dict(orient="index")
    out["spearman_area_logdensity"] = float(stats.spearmanr(tr["Area"].map({k: i for i, k in enumerate("ABCDEF")}),
                                                            np.log(tr["Density"])).statistic)
    prof = []
    ref_dens = 300.0
    for dens in (10, 40, 80, 300, 499, 501, 1500, 5000, 20000):
        x = np.zeros(len(idx))
        for j, i in enumerate(idx):
            n = names[i]
            if n == "log_Density":
                x[j] = np.log(dens) - np.log(ref_dens)
            else:
                x[j] = float(n == f"Area[{area_of(dens)}]") - float(n == f"Area[{area_of(ref_dens)}]")
        eta, se = float(x @ b), float(np.sqrt(x @ Vs @ x))
        prof.append({"density": dens, "area": area_of(dens), "rr_vs_density_300": np.exp(eta),
                     "lo": np.exp(eta - 1.96 * se), "hi": np.exp(eta + 1.96 * se)})
    pd.DataFrame(prof).to_csv(TAB / "glm_density_area_profile.csv", index=False)

    # where the Pearson dispersion comes from (very short exposures, a few extreme counts)
    d = glm.Design(tr, 7, "FS2")
    mu = np.exp(d.transform(tr) @ beta) * tr["Exposure"].to_numpy(float)
    y = tr["ClaimNb"].to_numpy(float)
    x2 = (y - mu) ** 2 / mu
    df_resid = len(tr) - len(beta)
    srt = np.sort(x2)[::-1]
    short = tr["Exposure"].to_numpy() <= 0.05
    out["dispersion"] = {"pearson_dispersion": float(x2.sum() / df_resid), "reported": phi,
                         "share_top100": float(srt[:100].sum() / x2.sum()), "share_top1000": float(srt[:1000].sum() / x2.sum()),
                         "share_exposure_le_0.05": float(x2[short].sum() / x2.sum()), "records_exposure_le_0.05": int(short.sum()),
                         "dispersion_without_exposure_le_0.05": float(x2[~short].sum() / (int((~short).sum()) - len(beta))),
                         "dispersion_without_top100": float(srt[100:].sum() / (df_resid - 100))}

    # out-of-fold calibration of the main model by exposure band, BonusMalus band and fold
    oof = pd.read_csv(MOD / "glm_fs2_oof.csv.gz")
    assert (oof["IDpol"].to_numpy() == tr["IDpol"].to_numpy()).all()
    tr["pred"] = oof["oof_rate"].to_numpy() * tr["Exposure"].to_numpy()
    eb = ob_table(tr, pd.cut(tr["Exposure"], [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.99, 3]), "exposure_band")
    bb = ob_table(tr, pd.cut(tr["BonusMalus"], [49, 50, 60, 70, 80, 90, 99, 100, 120, 300]), "bonusmalus_band")
    fb = ob_table(tr, tr["fold"], "fold")
    for t, n in ((eb, "exposure"), (bb, "bonusmalus"), (fb, "fold")):
        t.to_csv(TAB / f"glm_oof_calibration_by_{n}.csv", index=False)
    print(eb.round(3).to_string(index=False)); print(bb.round(3).to_string(index=False)); print(fb.round(4).to_string(index=False))

    # FS3 regional measures: one at a time, and leaving out one region at a time (7 knots)
    def fs3_point(sub, drop=()):
        dd = glm.Design(sub, 7, "FS3")
        X = dd.transform(sub)
        keep = [i for i, n in enumerate(dd.names) if n not in drop]
        X = X[:, keep]
        nz = X[:, 1:].std(axis=0) > 0              # drop constant columns (Area F only exists in Ile-de-France)
        cols = [0] + [j + 1 for j in np.flatnonzero(nz)]
        r = glm.SkFit(X[:, cols], sub)
        nm = [dd.names[keep[c]] for c in cols]
        return {k: float(np.exp(r.params[nm.index(k)])) for k in ("car_share_10pp", "income_k_eur") if k in nm}
    out["fs3_one_at_a_time"] = {"car_only": fs3_point(tr, ("income_k_eur",)), "income_only": fs3_point(tr, ("car_share_10pp",))}
    loo = []
    for reg in sorted(tr["Region"].unique()):
        rr = fs3_point(tr[tr["Region"].ne(reg)].reset_index(drop=True))
        loo.append({"left_out": reg, **rr})
        print("LOO", reg, {k: round(v, 3) for k, v in rr.items()}, flush=True)
    loo = pd.DataFrame(loo)
    loo.to_csv(TAB / "glm_fs3_leave_one_region_out.csv", index=False)
    out["fs3_loo_range"] = {"car_share_10pp": [float(loo["car_share_10pp"].min()), float(loo["car_share_10pp"].max())],
                            "income_k_eur": [float(loo["income_k_eur"].min()), float(loo["income_k_eur"].max())]}
    reg = pd.read_csv(ROOT / "data" / "processed" / "regional_external.csv")
    out["region_measures_corr"] = {"pearson": float(reg["car_commute_share_2012"].corr(reg["income_2012_eur_per_inh"])),
                                   "spearman": float(reg["car_commute_share_2012"].corr(reg["income_2012_eur_per_inh"], method="spearman")),
                                   "distinct_income_values": int(reg["income_2012_eur_per_inh"].nunique())}
    (MOD / "model_checks_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "area_density_ranges"}, indent=2, default=float))


if __name__ == "__main__":
    main()
