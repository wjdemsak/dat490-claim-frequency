"""Grid search for the random forest and Poisson gradient boosting on the five grouped training folds (no test data).
Usage: python scripts/10_tree_models_cv.py hgb | rf | summary
("summary" picks the lowest pooled out-of-fold deviance for each model and feature set)
"""

import gc
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "modeling_data.csv.gz"
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
CK = MOD / "tree_cv_checkpoints"
SEED = 490
FLOOR = 1e-6          # predicted rates are floored here before scoring (a rate of exactly 0 has infinite deviance)

# Same folds, deviance and feature sets as the GLM in 03_glm.py. The target is ClaimNb / Exposure with Exposure
# as the weight, and the category encoders are fit inside each fold.
NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CAT = ["VehBrand", "VehGas", "Area"]
FS = {"FS1": {"cat": CAT, "num": NUM},
      "FS2": {"cat": CAT + ["Region"], "num": NUM},
      "FS3": {"cat": CAT, "num": NUM + ["car_commute_share_2012", "income_2012_eur_per_inh"]}}
FS_LABEL = {"FS1": "No Region", "FS2": "Region", "FS3": "Commuting + income"}

# grids from our second tuning round (wider ranges around the first-round picks)
RF_GRID = {"max_depth": [10, 12, 20], "min_samples_leaf": [50, 100, 500]}
RF_FIXED = {"n_estimators": 100, "max_features": 0.5, "criterion": "poisson", "bootstrap": True}
HGB_GRID = {"learning_rate": [0.025, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [100, 500]}
HGB_MAX_ITER = 1000
# no early stopping; the number of boosting iterations is picked from staged predictions at these counts
HGB_CHECK = [25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000]


def load_train() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    del df
    assert len(tr) == 542_147 and tr["fold"].between(0, 4).all()
    return tr


def score(y: np.ndarray, e: np.ndarray, rate: np.ndarray) -> float:
    return mean_poisson_deviance(y / e, np.maximum(rate, FLOOR), sample_weight=e)


def rf_design(fit: pd.DataFrame, cols: dict):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32).fit(fit[cols["cat"]])
    return lambda d: np.hstack([d[cols["num"]].to_numpy(np.float32), enc.transform(d[cols["cat"]])])


def hgb_design(fit: pd.DataFrame, cols: dict):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan).fit(fit[cols["cat"]])
    k = len(cols["num"])
    mask = [False] * k + [True] * len(cols["cat"])
    return (lambda d: np.hstack([d[cols["num"]].to_numpy(float), enc.transform(d[cols["cat"]])])), mask


def run(model: str) -> None:
    tr = load_train()
    y, e = tr["ClaimNb"].to_numpy(float), tr["Exposure"].to_numpy(float)
    folds = sorted(tr["fold"].unique())
    CK.mkdir(parents=True, exist_ok=True)
    grid = RF_GRID if model == "rf" else HGB_GRID
    t0 = time.time()
    for fs, cols in FS.items():
        for vals in product(*grid.values()):
            cfg = dict(zip(grid.keys(), vals))
            tag = f"{model}_{fs}_" + "_".join(f"{k}{v}" for k, v in cfg.items())
            if (CK / f"{tag}.json").exists():
                print("checkpoint", tag, flush=True)
                continue
            if model == "rf":
                oof = {"all": np.empty(len(tr))}
            else:
                oof = {n: np.empty(len(tr)) for n in HGB_CHECK}
            rows = []
            for f in folds:
                fit_idx, val_idx = np.flatnonzero(tr["fold"].to_numpy() != f), np.flatnonzero(tr["fold"].to_numpy() == f)
                fit_df, val_df = tr.iloc[fit_idx], tr.iloc[val_idx]
                ts = time.time()
                if model == "rf":
                    tf = rf_design(fit_df, cols)
                    m = RandomForestRegressor(**RF_FIXED, **cfg, n_jobs=-1, random_state=SEED)
                    m.fit(tf(fit_df), y[fit_idx] / e[fit_idx], sample_weight=e[fit_idx])
                    oof["all"][val_idx] = m.predict(tf(val_df))
                    rows.append({"fold": int(f), "n_iter": None, "deviance": score(y[val_idx], e[val_idx], oof["all"][val_idx]),
                                 "fit_seconds": time.time() - ts})
                else:
                    tf, mask = hgb_design(fit_df, cols)
                    m = HistGradientBoostingRegressor(loss="poisson", max_iter=HGB_MAX_ITER, early_stopping=False,
                                                      categorical_features=mask, random_state=SEED, **cfg)
                    m.fit(tf(fit_df), y[fit_idx] / e[fit_idx], sample_weight=e[fit_idx])
                    Xv = tf(val_df)
                    for it, pred in enumerate(m.staged_predict(Xv), start=1):
                        if it in oof:
                            oof[it][val_idx] = pred
                    for n in HGB_CHECK:
                        rows.append({"fold": int(f), "n_iter": n, "deviance": score(y[val_idx], e[val_idx], oof[n][val_idx]),
                                     "fit_seconds": time.time() - ts})
                del m
                gc.collect()
            res = []
            for key, pred in oof.items():
                n_iter = None if model == "rf" else key
                res.append({"model": model, "feature_set": fs, **cfg, "n_iter": n_iter,
                            "pooled_oof_deviance": score(y, e, pred), "n_floored": int((pred < FLOOR).sum()),
                            "folds": [r for r in rows if r["n_iter"] == n_iter]})
                np.save(CK / f"{tag}_it{n_iter}.npy" if n_iter else CK / f"{tag}.npy", pred)
            (CK / f"{tag}.json").write_text(json.dumps(res, default=float))
            best = min(res, key=lambda r: r["pooled_oof_deviance"])
            print(f"{tag}: best pooled {best['pooled_oof_deviance']:.6f} (n_iter={best['n_iter']}) "
                  f"[{time.time() - t0:.0f}s]", flush=True)


def summary() -> None:
    tr = load_train()
    y, e = tr["ClaimNb"].to_numpy(float), tr["Exposure"].to_numpy(float)
    glm_cv = pd.read_csv(TAB / "glm_cv_summary.csv")
    glm_folds = pd.read_csv(TAB / "glm_cv_folds.csv")
    glm_sel = json.loads((MOD / "glm_summary.json").read_text())["selected_knots"]
    bench = float(glm_cv["benchmark_deviance"].iloc[0])
    # same constant benchmark, recomputed as a check
    b = np.empty(len(tr))
    for f in range(5):
        m = tr["fold"].to_numpy() == f
        b[m] = y[~m].sum() / e[~m].sum()
    assert abs(score(y, e, b) - bench) < 1e-12
    allres = [r for p in sorted(CK.glob("*.json")) for r in json.loads(p.read_text())]
    grid = pd.DataFrame([{k: v for k, v in r.items() if k != "folds"} for r in allres])
    grid.to_csv(TAB / "tree_cv_grid.csv", index=False)
    rows, fold_rows, selected = [], [], {}
    for fs in FS:
        g = glm_cv.query("feature_set == @fs and drivage_knots == @glm_sel[@fs]").iloc[0]
        rows.append({"model": "Poisson GLM", "feature_set": fs, "feature_set_label": FS_LABEL[fs],
                     "cv_deviance": g.pooled_oof_deviance, "settings": f"driver-age spline, {glm_sel[fs]} knots"})
        for r in glm_folds.query("feature_set == @fs and drivage_knots == @glm_sel[@fs]").itertuples():
            fold_rows.append({"model": "Poisson GLM", "feature_set": fs, "fold": r.fold, "deviance": r.deviance})
    for model, name in (("rf", "Random forest"), ("hgb", "Poisson gradient boosting")):
        for fs in FS:
            cand = [r for r in allres if r["model"] == model and r["feature_set"] == fs]
            assert cand, f"no results for {model} {fs}"
            best = min(cand, key=lambda r: r["pooled_oof_deviance"])
            params = {k: best[k] for k in (RF_GRID if model == "rf" else HGB_GRID)}
            if model == "rf":
                params.update({k: RF_FIXED[k] for k in ("n_estimators", "max_features")})
            else:
                params["max_iter"] = best["n_iter"]
            selected[f"{model}_{fs}"] = params
            rows.append({"model": name, "feature_set": fs, "feature_set_label": FS_LABEL[fs],
                         "cv_deviance": best["pooled_oof_deviance"],
                         "settings": ", ".join(f"{k}={v}" for k, v in params.items())})
            for fr in best["folds"]:
                fold_rows.append({"model": name, "feature_set": fs, "fold": fr["fold"], "deviance": fr["deviance"]})
            tag = f"{model}_{fs}_" + "_".join(f"{k}{best[k]}" for k in (RF_GRID if model == "rf" else HGB_GRID))
            src = CK / (f"{tag}_it{best['n_iter']}.npy" if model == "hgb" else f"{tag}.npy")
            pd.DataFrame({"IDpol": tr["IDpol"], "fold": tr["fold"], "oof_rate": np.load(src)}).to_csv(
                MOD / f"{model}_{fs.lower()}_oof.csv.gz", index=False)
    out = pd.DataFrame(rows)
    out["benchmark_deviance"] = bench
    out["reduction_pct"] = 100 * (1 - out["cv_deviance"] / bench)
    out["rank"] = out["cv_deviance"].rank().astype(int)
    out.to_csv(TAB / "cv_model_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TAB / "cv_model_comparison_folds.csv", index=False)
    (MOD / "tree_selected_hyperparameters.json").write_text(json.dumps(
        {"random_forest_fixed": RF_FIXED, "random_forest_grid": RF_GRID, "hgb_grid": HGB_GRID,
         "hgb_iterations_checked": HGB_CHECK, "hgb_early_stopping": False, "prediction_floor": FLOOR,
         "selected": selected, "selection": "lowest pooled out-of-fold deviance on the five saved grouped folds",
         "test_set_used": False}, indent=2, default=str))
    pd.set_option("display.width", 220)
    print(out[["model", "feature_set_label", "cv_deviance", "reduction_pct", "rank", "settings"]].to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode in ("rf", "hgb"):
        run(mode)
    elif mode == "summary":
        summary()
    else:
        sys.exit("usage: python scripts/10_tree_models_cv.py hgb | rf | summary")
