"""Poisson GLM from the Methodology (Eq. 1), training data only (the test set is not used here).
Grouped CV picks the number of driver-age knots for each feature set, then we refit on all training records and
save the coefficients, calibration tables and adjusted curves.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "modeling_data.csv.gz"
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
CATS = ["VehPower", "VehBrand", "VehGas", "Area", "Region"]
KNOTS = (3, 5, 7)          # driver-age knots to try (sklearn counts the two boundary knots); vehicle age uses 3
FEATURE_SETS = {"FS1": "Original predictors without Region", "FS2": "Original predictors with Region (main)",
                "FS3": "Without Region + car-commuting share + household income"}


# Design matrix: cubic splines for driver and vehicle age, log(BonusMalus), log(Density) and one-hot categories.
# The spline knots (quantiles) and reference levels (largest exposure) are learned from the data passed in, so in
# CV they only ever see the fitting folds.
class Design:
    def __init__(self, train: pd.DataFrame, k_drv: int, fs: str):
        self.fs, self.k_drv = fs, k_drv
        self.cats = [c for c in CATS if c != "Region" or fs == "FS2"]
        self.sp_d = SplineTransformer(n_knots=k_drv, degree=3, knots="quantile", include_bias=False,
                                      extrapolation="linear").fit(train[["DrivAge"]])
        self.sp_v = SplineTransformer(n_knots=3, degree=3, knots="quantile", include_bias=False,
                                      extrapolation="linear").fit(train[["VehAge"]])
        self.ref, self.levels = {}, {}
        for c in self.cats:
            ex = train.groupby(c, observed=True)["Exposure"].sum()
            self.ref[c] = ex.idxmax()
            self.levels[c] = [v for v in sorted(ex.index, key=str) if v != self.ref[c]]
        self.names = (["const"] + [f"DrivAge_s{j + 1}" for j in range(self.sp_d.n_features_out_)]
                      + [f"VehAge_s{j + 1}" for j in range(self.sp_v.n_features_out_)] + ["log_BonusMalus", "log_Density"]
                      + (["car_share_10pp", "income_k_eur"] if fs == "FS3" else [])
                      + [f"{c}[{v}]" for c in self.cats for v in self.levels[c]])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = [np.ones(len(df)), *self.sp_d.transform(df[["DrivAge"]]).T, *self.sp_v.transform(df[["VehAge"]]).T,
                np.log(df["BonusMalus"].to_numpy(float)), np.log(df["Density"].to_numpy(float))]
        if self.fs == "FS3":
            cols += [10 * df["car_commute_share_2012"].to_numpy(float),       # per 10 percentage points
                     df["income_2012_eur_per_inh"].to_numpy(float) / 1000]    # per EUR 1,000 per inhabitant
        for c in self.cats:
            v = df[c].to_numpy()
            unseen = set(pd.unique(v)) - set(self.levels[c]) - {self.ref[c]}
            assert not unseen, (c, unseen)
            cols += [(v == lev).astype(float) for lev in self.levels[c]]
        X = np.column_stack(cols)
        assert X.shape[1] == len(self.names)
        return X


# Same unpenalised Poisson GLM fit with scikit-learn, used in CV because statsmodels needs far more memory.
# With target N/e and weight e it gives the same estimates as counts with a log(e) offset.
# .params has the intercept first, like statsmodels.
class SkFit:
    def __init__(self, X: np.ndarray, df: pd.DataFrame):
        e = df["Exposure"].to_numpy(float)
        m = PoissonRegressor(alpha=0.0, solver="newton-cholesky", tol=1e-9, max_iter=300)
        m.fit(X[:, 1:], df["ClaimNb"].to_numpy(float) / e, sample_weight=e)
        self.params = np.r_[m.intercept_, m.coef_]
        self.converged = m.n_iter_ < 300


def fit_cv(train: pd.DataFrame, k: int, fs: str):
    d = Design(train, k, fs)
    return d, SkFit(d.transform(train), train)


def fit(train: pd.DataFrame, k: int, fs: str, scale=None):
    d = Design(train, k, fs)
    m = sm.GLM(train["ClaimNb"].to_numpy(float), d.transform(train), family=sm.families.Poisson(),
               offset=np.log(train["Exposure"].to_numpy(float)))
    r = m.fit(scale=scale) if scale else m.fit()
    return d, r


def predict_rate(d: Design, r, df: pd.DataFrame) -> np.ndarray:
    return np.exp(d.transform(df) @ r.params)          # claims per policy-year (offset excluded)


# exposure-weighted mean Poisson deviance of the annual rate N/e
def score(df: pd.DataFrame, rate: np.ndarray) -> float:
    e = df["Exposure"].to_numpy(float)
    return mean_poisson_deviance(df["ClaimNb"].to_numpy(float) / e, rate, sample_weight=e)


# exact (Garwood) Poisson interval for an observed count n
def garwood(n: float, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if n == 0 else stats.chi2.ppf(alpha / 2, 2 * n) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2
    return lo, hi


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    MOD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_csv(DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    assert len(tr) == 542_147 and tr["fold"].between(0, 4).all()
    folds = sorted(tr["fold"].unique())

    # grouped CV over knots x feature sets; the benchmark is the constant rate of the fitting folds
    cv_rows, oof = [], {}
    bench = np.empty(len(tr))
    for f in folds:
        fit_idx, val_idx = tr.index[tr["fold"] != f], tr.index[tr["fold"] == f]
        bench[val_idx] = tr.loc[fit_idx, "ClaimNb"].sum() / tr.loc[fit_idx, "Exposure"].sum()
    ck = MOD / "cv_checkpoints"          # each finished run is saved, so a crash doesn't mean starting over
    ck.mkdir(exist_ok=True)
    for fs in FEATURE_SETS:
        for k in KNOTS:
            f_rows, f_pred = ck / f"{fs}_k{k}_rows.json", ck / f"{fs}_k{k}_oof.npy"
            if f_rows.exists() and f_pred.exists():
                cv_rows += json.loads(f_rows.read_text())
                oof[(fs, k)] = np.load(f_pred)
                print(f"{fs} k={k}: loaded checkpoint", flush=True)
                continue
            pred, rows_k = np.empty(len(tr)), []
            for f in folds:
                fit_idx, val_idx = tr.index[tr["fold"] != f], tr.index[tr["fold"] == f]
                d, r = fit_cv(tr.loc[fit_idx], k, fs)
                pred[val_idx] = predict_rate(d, r, tr.loc[val_idx])
                rows_k.append({"feature_set": fs, "drivage_knots": k, "fold": int(f), "n_params": len(d.names),
                               "deviance": score(tr.loc[val_idx], pred[val_idx]),
                               "benchmark_deviance": score(tr.loc[val_idx], bench[val_idx]),
                               "converged": bool(r.converged)})
                del d, r
                gc.collect()
            np.save(f_pred, pred)
            f_rows.write_text(json.dumps(rows_k))
            cv_rows += rows_k
            oof[(fs, k)] = pred
            print(f"{fs} k={k}: pooled OOF deviance {score(tr, pred):.5f}  ({time.time() - t0:.0f}s)", flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(TAB / "glm_cv_folds.csv", index=False)
    pooled = (cv.groupby(["feature_set", "drivage_knots"])
              .agg(n_params=("n_params", "first"), fold_mean=("deviance", "mean"), fold_sd=("deviance", "std"),
                   all_converged=("converged", "all")).reset_index())
    pooled["pooled_oof_deviance"] = [score(tr, oof[(r.feature_set, r.drivage_knots)]) for r in pooled.itertuples()]
    bench_dev = score(tr, bench)
    pooled["benchmark_deviance"] = bench_dev
    pooled["deviance_reduction_pct"] = 100 * (1 - pooled["pooled_oof_deviance"] / bench_dev)
    pooled.to_csv(TAB / "glm_cv_summary.csv", index=False)
    best_k = {fs: int(pooled[pooled.feature_set == fs].sort_values("pooled_oof_deviance").iloc[0].drivage_knots)
              for fs in FEATURE_SETS}
    print(pooled.round(5).to_string(index=False))
    print("selected driver-age knots:", best_k)

    # out-of-fold calibration of the main model (FS2, selected knots)
    k2 = best_k["FS2"]
    tr["oof_rate"] = oof[("FS2", k2)]
    tr["oof_claims"] = tr["oof_rate"] * tr["Exposure"]
    tr.loc[:, ["IDpol", "fold", "ClaimNb", "Exposure", "Region", "oof_rate"]].to_csv(MOD / "glm_fs2_oof.csv.gz", index=False)
    rows = []
    def cal(name, g):
        o, p, ex = g["ClaimNb"].sum(), g["oof_claims"].sum(), g["Exposure"].sum()
        lo, hi = garwood(o)
        return {"group": name, "records": len(g), "policy_years": ex, "observed_claims": o, "predicted_claims": p,
                "obs_rate_100py": 100 * o / ex, "pred_rate_100py": 100 * p / ex, "o_p": o / p, "o_p_lo": lo / p, "o_p_hi": hi / p}
    rows.append(cal("All training (out-of-fold)", tr))
    pd.DataFrame(rows).to_csv(TAB / "glm_calibration_overall.csv", index=False)
    # risk deciles: boundaries from the out-of-fold predictions (exposure-weighted deciles)
    order = np.argsort(tr["oof_rate"].to_numpy())
    cumex = np.cumsum(tr["Exposure"].to_numpy()[order]) / tr["Exposure"].sum()
    dec = np.empty(len(tr), dtype=int)
    dec[order] = np.minimum((cumex * 10).astype(int), 9) + 1
    tr["risk_decile"] = dec
    pd.DataFrame([cal(int(q), g) for q, g in tr.groupby("risk_decile")]).to_csv(TAB / "glm_calibration_deciles.csv", index=False)
    pd.DataFrame([cal(rg, g) for rg, g in tr.groupby("Region")]).sort_values("o_p").to_csv(
        TAB / "glm_calibration_regions.csv", index=False)
    # same regional check for FS1 and FS3, to compare with FS2
    tr["oof_claims_fs1"] = oof[("FS1", best_k["FS1"])] * tr["Exposure"]
    tr["oof_claims_fs3"] = oof[("FS3", best_k["FS3"])] * tr["Exposure"]
    reg_cmp = tr.groupby("Region").agg(observed=("ClaimNb", "sum"), fs1=("oof_claims_fs1", "sum"),
                                       fs2=("oof_claims", "sum"), fs3=("oof_claims_fs3", "sum"),
                                       policy_years=("Exposure", "sum"))
    for c in ("fs1", "fs2", "fs3"):
        reg_cmp[f"o_p_{c}"] = reg_cmp["observed"] / reg_cmp[c]
    reg_cmp.to_csv(TAB / "glm_calibration_regions_by_feature_set.csv")

    # final fits on all training records with statsmodels (for standard errors);
    # intervals use the Pearson (quasi-Poisson) scale
    summary = {"selected_knots": best_k, "benchmark_deviance": bench_dev, "train_records": len(tr),
               "train_claims": int(tr["ClaimNb"].sum()), "train_policy_years": float(tr["Exposure"].sum())}
    for fs in FEATURE_SETS:
        d, r = fit(tr, best_k[fs], fs)
        phi = float(r.pearson_chi2 / r.df_resid)
        _, rq = fit(tr, best_k[fs], fs, scale="X2")
        coef = pd.DataFrame({"term": d.names, "beta": r.params, "se_model": r.bse, "se_quasi": rq.bse})
        if fs == "FS3":                                   # regional terms vary over 22 regions only -> cluster by region
            m = sm.GLM(tr["ClaimNb"].to_numpy(float), d.transform(tr), family=sm.families.Poisson(),
                       offset=np.log(tr["Exposure"].to_numpy(float)))
            rc = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(tr["Region"])[0]})
            coef["se_cluster_region"] = rc.bse
        coef["rate_ratio"] = np.exp(coef["beta"])
        crit = pd.Series(1.96, index=coef.index)
        se = coef["se_quasi"].copy()
        coef["interval"] = "quasi-Poisson (Pearson scale), normal"
        if fs == "FS3":     # region-level measures: 22 clusters -> clustered SE with t(21) critical value
            reg_terms = coef["term"].isin(["car_share_10pp", "income_k_eur"])
            se[reg_terms] = coef.loc[reg_terms, "se_cluster_region"]
            crit[reg_terms] = stats.t.ppf(0.975, 21)
            coef.loc[reg_terms, "interval"] = "clustered by region (22), t(21)"
            coef.loc[~reg_terms, "se_cluster_region"] = np.nan    # unreliable for individual-level terms (rank 21)
        coef["rr_lo"], coef["rr_hi"] = np.exp(coef["beta"] - crit * se), np.exp(coef["beta"] + crit * se)
        coef["p_value"] = 2 * stats.norm.sf(np.abs(coef["beta"] / se))
        if fs == "FS3":
            coef.loc[reg_terms, "p_value"] = 2 * stats.t.sf(np.abs(coef.loc[reg_terms, "beta"] / se[reg_terms]), 21)
        coef.to_csv(TAB / f"glm_{fs.lower()}_coefficients.csv", index=False)
        summary[fs] = {"knots": best_k[fs], "n_params": len(d.names), "pearson_dispersion": phi,
                       "deviance": float(r.deviance), "null_deviance": float(r.null_deviance), "aic": float(r.aic),
                       "converged": bool(r.converged), "reference_levels": {k: str(v) for k, v in d.ref.items()},
                       "drivage_knot_values": d.sp_d.bsplines_[0].t[3:-3].round(2).tolist(),
                       "vehage_knot_values": d.sp_v.bsplines_[0].t[3:-3].round(2).tolist()}
        if fs == "FS2":
            main_d, main_q = d, rq
            np.save(MOD / "glm_fs2_cov_quasi.npy", rq.cov_params())
            np.save(MOD / "glm_fs2_params.npy", rq.params)
            (MOD / "glm_fs2_terms.json").write_text(json.dumps(d.names))
        print(f"final {fs}: k={best_k[fs]}, params={len(d.names)}, Pearson dispersion={phi:.3f}", flush=True)
        del r
        gc.collect()

    # adjusted curves for the main model (delta-method intervals)
    beta, V = main_q.params, main_q.cov_params()
    def curve(var, grid, ref, cols):
        base = tr.iloc[[0] * len(grid)].copy()
        base[var] = grid
        refrow = tr.iloc[[0]].copy()
        refrow[var] = ref
        D = main_d.transform(base)[:, cols] - main_d.transform(refrow)[:, cols]
        eta = D @ beta[cols]
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, V[np.ix_(cols, cols)], D))
        return pd.DataFrame({var: grid, "rate_ratio": np.exp(eta), "lo": np.exp(eta - 1.96 * se), "hi": np.exp(eta + 1.96 * se)})
    idx = {n: i for i, n in enumerate(main_d.names)}
    drv_cols = [idx[n] for n in main_d.names if n.startswith("DrivAge_s")]
    veh_cols = [idx[n] for n in main_d.names if n.startswith("VehAge_s")]
    curve("DrivAge", np.arange(18, 91), 45, drv_cols).to_csv(TAB / "glm_curve_drivage.csv", index=False)
    curve("VehAge", np.arange(0, 26), 5, veh_cols).to_csv(TAB / "glm_curve_vehage.csv", index=False)
    curve("BonusMalus", np.arange(50, 151, 5), 50, [idx["log_BonusMalus"]]).to_csv(TAB / "glm_curve_bonusmalus.csv", index=False)

    summary["runtime_sec"] = round(time.time() - t0, 1)
    (MOD / "glm_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "FS3"}, indent=2, default=str))


if __name__ == "__main__":
    main()
