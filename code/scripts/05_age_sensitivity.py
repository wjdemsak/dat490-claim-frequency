"""Extra driver-age, BonusMalus and vehicle-age checks on the main GLM (FS2, 7 knots), refit on all training records.
Intervals use the Pearson (quasi-Poisson) scale.
"""

import gc
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
spec = importlib.util.spec_from_file_location("glm", ROOT / "scripts" / "03_glm.py")
glm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(glm)

AGE_BANDS = [(17, 20, "18-20"), (20, 24, "21-24"), (24, 29, "25-29"), (29, 39, "30-39"), (39, 49, "40-49"),
             (49, 59, "50-59"), (59, 69, "60-69"), (69, 79, "70-79"), (79, 120, "80+")]
VEH_BANDS = [(-1, 0, "0"), (0, 1, "1"), (1, 2, "2"), (2, 4, "3-4"), (4, 6, "5-6"), (6, 9, "7-9"), (9, 12, "10-12"),
             (12, 15, "13-15"), (15, 19, "16-19"), (19, 24, "20-24"), (24, 29, "25-29"), (29, 200, "30+")]


def quasi_fit(X, tr):
    m = sm.GLM(tr["ClaimNb"].to_numpy(float), X, family=sm.families.Poisson(), offset=np.log(tr["Exposure"].to_numpy(float)))
    return m.fit(scale="X2")


def banded(tr, X, d, var, bands, ref, drop_prefix):
    cut = pd.cut(tr[var], bins=[b[0] for b in bands] + [bands[-1][1]], labels=[b[2] for b in bands])
    other = [i for i, n in enumerate(d.names) if not n.startswith(drop_prefix)]
    dummies = pd.get_dummies(cut).drop(columns=ref).astype(float)
    res = quasi_fit(np.column_stack([X[:, other], dummies.to_numpy()]), tr)
    k = len(other)
    rr = pd.DataFrame({"rate_ratio": np.exp(res.params[k:]), "lo": np.exp(res.params[k:] - 1.96 * res.bse[k:]),
                       "hi": np.exp(res.params[k:] + 1.96 * res.bse[k:])}, index=dummies.columns)
    rr.loc[ref] = [1.0, 1.0, 1.0]                                   # reference band
    g = tr.groupby(cut, observed=True).agg(records=("IDpol", "size"), policy_years=("Exposure", "sum"),
                                           claims=("ClaimNb", "sum"), mean_bonusmalus=("BonusMalus", "mean"))
    out = g.join(rr).loc[[b[2] for b in bands]].rename_axis("band").reset_index()
    return out, res.deviance


def main() -> None:
    df = pd.read_csv(glm.DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    summ = json.loads((MOD / "glm_summary.json").read_text())
    phi, dev_main = summ["FS2"]["pearson_dispersion"], summ["FS2"]["deviance"]
    d = glm.Design(tr, 7, "FS2")
    X = d.transform(tr)
    drv = [i for i, n in enumerate(d.names) if n.startswith("DrivAge_s")]
    grid = pd.DataFrame({"DrivAge": np.arange(18, 91)})
    Dg = d.sp_d.transform(grid) - d.sp_d.transform(pd.DataFrame({"DrivAge": [45]}))
    res_out = {}

    # driver-age curve without BonusMalus
    keep = [i for i, n in enumerate(d.names) if n != "log_BonusMalus"]
    r = quasi_fit(X[:, keep], tr)
    pos = [keep.index(i) for i in drv]
    V = r.cov_params()[np.ix_(pos, pos)]
    eta = Dg @ r.params[pos]
    se = np.sqrt(np.einsum("ij,jk,ik->i", Dg, V, Dg))
    pd.DataFrame({"DrivAge": grid["DrivAge"], "rate_ratio_no_bm": np.exp(eta), "lo": np.exp(eta - 1.96 * se),
                  "hi": np.exp(eta + 1.96 * se)}).to_csv(TAB / "glm_curve_drivage_no_bonusmalus.csv", index=False)
    res_out["no_bm"] = {"deviance": float(r.deviance), "rr_vs45": {a: round(float(np.exp(eta[a - 18])), 3) for a in (18, 20, 25, 30, 35, 65, 80)}}
    del r
    gc.collect()

    # age bands instead of the splines (driver age, then vehicle age)
    ab, _ = banded(tr, X, d, "DrivAge", AGE_BANDS, "40-49", "DrivAge_s")
    ab.to_csv(TAB / "glm_drivage_bands.csv", index=False)
    vb, dev_vb = banded(tr, X, d, "VehAge", VEH_BANDS, "5-6", "VehAge_s")
    vb.to_csv(TAB / "glm_vehage_bands.csv", index=False)
    res_out["vehage_bands_deviance"] = float(dev_vb)

    # driver-age spline x log(BM/50) interaction, quasi-likelihood test against the main model
    lbm = np.log(tr["BonusMalus"].to_numpy(float) / 50)
    Xi = np.column_stack([X, X[:, drv] * lbm[:, None]])
    ri = glm.SkFit(Xi, tr)
    mu = np.exp(Xi @ ri.params) * tr["Exposure"].to_numpy(float)
    y = tr["ClaimNb"].to_numpy(float)
    dev_i = 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
    ddev, ddf = dev_main - dev_i, len(drv)
    res_out["age_x_bm"] = {"deviance_drop": ddev, "df": ddf, "quasi_chi2": ddev / phi,
                           "p_quasi_chi2": float(stats.chi2.sf(ddev / phi, ddf)),
                           "p_quasi_F": float(stats.f.sf(ddev / ddf / phi, ddf, len(tr) - Xi.shape[1]))}
    del Xi, ri, mu
    gc.collect()

    # main-model rate ratio at each age's median BonusMalus, vs (age 45, BonusMalus 50)
    coef = pd.read_csv(TAB / "glm_fs2_coefficients.csv").set_index("term")
    b_bm = coef.loc["log_BonusMalus", "beta"]
    curve = pd.read_csv(TAB / "glm_curve_drivage.csv").set_index("DrivAge")
    med = tr.groupby("DrivAge")["BonusMalus"].median()
    rows = []
    for a in (18, 20, 22, 25, 28, 30, 35, 40, 45, 55, 65, 75):
        rows.append({"DrivAge": a, "median_bonusmalus": float(med[a]), "rr_same_bm": float(curve.loc[a, "rate_ratio"]),
                     "rr_at_typical_bm": float(curve.loc[a, "rate_ratio"] * (med[a] / 50) ** b_bm)})
    pd.DataFrame(rows).to_csv(TAB / "glm_drivage_at_typical_bonusmalus.csv", index=False)
    share50 = tr.assign(b50=tr["BonusMalus"].eq(50)).groupby(pd.cut(tr["DrivAge"], [17, 20, 24, 29, 44, 49, 120]),
                                                               observed=True)["b50"].mean()
    res_out["share_at_bm50_by_age"] = {str(k): round(float(v), 4) for k, v in share50.items()}
    (MOD / "age_sensitivity_summary.json").write_text(json.dumps(res_out, indent=2, default=float))
    print(json.dumps(res_out, indent=2, default=float))
    print(ab.round(3).to_string(index=False))
    print(vb.round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
