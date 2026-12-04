"""Final evaluation in three stages: freeze (save the CV choices), cvextras (permutation importance and the
no-BonusMalus check on the validation folds) and test (refit on all training data, score the test set once).
Usage: python scripts/11_final_evaluation.py freeze | cvextras | test [--rerun]
"""

import gc
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
DATA = ROOT / "data" / "processed" / "modeling_data.csv.gz"
SEED = 490


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


glm = _load("glm", "03_glm.py")
trees = _load("trees", "10_tree_models_cv.py")
MODELS = {"glm": "Poisson GLM", "rf": "Random forest", "hgb": "Poisson gradient boosting"}
FS_LABEL = {"FS1": "No Region", "FS2": "Region", "FS3": "Commuting + income"}


# one frozen model (GLM, forest or boosting) fit on a training frame; predict() returns annual claim rates
class Fitted:
    def __init__(self, model: str, fs: str, params: dict, fit_df: pd.DataFrame, drop_bm: bool = False):
        self.model, self.fs, self.drop_bm = model, fs, drop_bm
        y = fit_df["ClaimNb"].to_numpy(float)
        e = fit_df["Exposure"].to_numpy(float)
        if model == "glm":
            self.d = glm.Design(fit_df, int(params["drivage_knots"]), fs)
            self.keep = [i for i, n in enumerate(self.d.names) if not (drop_bm and n == "log_BonusMalus")]
            self.fit = glm.SkFit(self.d.transform(fit_df)[:, self.keep], fit_df)
            return
        cols = {"cat": list(trees.FS[fs]["cat"]), "num": [c for c in trees.FS[fs]["num"] if not (drop_bm and c == "BonusMalus")]}
        if model == "rf":
            self.tf = trees.rf_design(fit_df, cols)
            p = {k: params[k] for k in ("max_depth", "min_samples_leaf", "n_estimators", "max_features")}
            self.m = RandomForestRegressor(criterion="poisson", bootstrap=True, n_jobs=-1, random_state=SEED, **p)
        else:
            self.tf, mask = trees.hgb_design(fit_df, cols)
            p = {k: params[k] for k in ("learning_rate", "max_leaf_nodes", "min_samples_leaf", "max_iter")}
            self.m = HistGradientBoostingRegressor(loss="poisson", early_stopping=False, categorical_features=mask,
                                                   random_state=SEED, **p)
        self.m.fit(self.tf(fit_df), y / e, sample_weight=e)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model == "glm":
            return np.exp(self.d.transform(df)[:, self.keep] @ self.fit.params)
        return self.m.predict(self.tf(df))


def score(df: pd.DataFrame, rate: np.ndarray) -> float:
    return trees.score(df["ClaimNb"].to_numpy(float), df["Exposure"].to_numpy(float), rate)


def garwood(o: float, p: float) -> tuple[float, float]:
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
    return lo / p, stats.chi2.ppf(0.975, 2 * o + 2) / 2 / p


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    te = df[df["partition"].eq("test")].reset_index(drop=True)
    assert len(tr) == 542_147 and len(te) == 135_844
    return tr, te


def frozen() -> dict:
    return json.loads((MOD / "frozen_models.json").read_text())


# stage 1: save the settings picked by CV to outputs/models/frozen_models.json
def freeze() -> None:
    glm_sel = json.loads((MOD / "glm_summary.json").read_text())["selected_knots"]
    tree_sel = json.loads((MOD / "tree_selected_hyperparameters.json").read_text())
    cmp_ = pd.read_csv(TAB / "cv_model_comparison.csv")
    out = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule": "lowest pooled out-of-fold deviance on the five saved "
           "grouped training folds; no test data used", "models": {}}
    for fs in ("FS1", "FS2", "FS3"):
        out["models"][f"glm_{fs}"] = {"drivage_knots": int(glm_sel[fs])}
        for m in ("rf", "hgb"):
            out["models"][f"{m}_{fs}"] = tree_sel["selected"][f"{m}_{fs}"]
    out["cv_deviance"] = {f"{k}_{r.feature_set}": float(r.cv_deviance) for r in cmp_.itertuples()
                          for k, v in MODELS.items() if v == r.model}
    out["sources_sha256"] = {f: hashlib.sha256((p).read_bytes()).hexdigest() for f, p in
                             (("cv_model_comparison.csv", TAB / "cv_model_comparison.csv"),
                              ("tree_selected_hyperparameters.json", MOD / "tree_selected_hyperparameters.json"),
                              ("glm_summary.json", MOD / "glm_summary.json"))}
    (MOD / "frozen_models.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["models"], indent=1))


# stage 2: checks on the validation folds (no test data)
PERM_GROUPS = {"DrivAge": ["DrivAge"], "BonusMalus": ["BonusMalus"], "VehAge": ["VehAge"], "VehPower": ["VehPower"],
               "VehBrand": ["VehBrand"], "VehGas": ["VehGas"], "Area": ["Area"], "Density": ["Density"],
               "Region": ["Region"], "Area + Density (together)": ["Area", "Density"],
               "DrivAge + BonusMalus (together)": ["DrivAge", "BonusMalus"]}


def cvextras() -> None:
    tr, _ = load()
    fz = frozen()["models"]
    rng = np.random.default_rng(SEED)
    perm_rows, nobm_rows = [], []
    t0 = time.time()
    for model in MODELS:
        key = f"{model}_FS2"
        nobm_pred = np.empty(len(tr))
        for f in range(5):
            fit_df, val = tr[tr["fold"] != f], tr[tr["fold"] == f].copy()
            mdl = Fitted(model, "FS2", fz[key], fit_df)
            base = score(val, mdl.predict(val))
            for name, cols in PERM_GROUPS.items():
                shuf = val.copy()
                idx = rng.permutation(len(val))          # the same row shuffle for every column of a group
                for c in cols:
                    shuf[c] = val[c].to_numpy()[idx]
                perm_rows.append({"model": MODELS[model], "feature": name, "fold": f, "base_deviance": base,
                                  "permuted_deviance": score(shuf, mdl.predict(shuf))})
            del mdl
            gc.collect()
            nb = Fitted(model, "FS2", fz[key], fit_df, drop_bm=True)
            nobm_pred[val.index] = nb.predict(val)
            nobm_rows.append({"model": MODELS[model], "fold": f, "deviance_no_bonusmalus": score(val, nobm_pred[val.index])})
            del nb
            gc.collect()
            print(f"{model} fold {f} done [{time.time() - t0:.0f}s]", flush=True)
        nobm_rows.append({"model": MODELS[model], "fold": "pooled", "deviance_no_bonusmalus": score(tr, nobm_pred)})
    perm = pd.DataFrame(perm_rows)
    perm["increase"] = perm["permuted_deviance"] - perm["base_deviance"]
    perm["increase_pct"] = 100 * perm["increase"] / perm["base_deviance"]
    perm.to_csv(TAB / "cv_permutation_importance_folds.csv", index=False)
    summ = perm.groupby(["model", "feature"]).agg(mean_increase_pct=("increase_pct", "mean"),
                                                   sd_increase_pct=("increase_pct", "std")).reset_index()
    summ["rank"] = summ.groupby("model")["mean_increase_pct"].rank(ascending=False).astype(int)
    summ.sort_values(["model", "rank"]).to_csv(TAB / "cv_permutation_importance.csv", index=False)
    nobm = pd.DataFrame(nobm_rows)
    cmp_ = pd.read_csv(TAB / "cv_model_comparison.csv")
    base = cmp_[cmp_["feature_set"].eq("FS2")].set_index("model")["cv_deviance"]
    bench = float(cmp_["benchmark_deviance"].iloc[0])
    pooled = nobm[nobm["fold"].eq("pooled")].set_index("model")["deviance_no_bonusmalus"]
    tab = pd.DataFrame({"cv_deviance_with_bm": base, "cv_deviance_without_bm": pooled})
    tab["reduction_with_bm_pct"] = 100 * (1 - tab["cv_deviance_with_bm"] / bench)
    tab["reduction_without_bm_pct"] = 100 * (1 - tab["cv_deviance_without_bm"] / bench)
    tab.to_csv(TAB / "cv_bonusmalus_removal.csv")
    nobm.to_csv(TAB / "cv_bonusmalus_removal_folds.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.sort_values(["model", "rank"]).round(3).to_string(index=False))
    print(tab.round(6).to_string())


# stage 3: test evaluation
def oof_rates(model: str, fs: str, tr: pd.DataFrame) -> np.ndarray:
    if model == "glm":
        k = frozen()["models"][f"glm_{fs}"]["drivage_knots"]
        return np.load(MOD / "cv_checkpoints" / f"{fs}_k{k}_oof.npy")
    o = pd.read_csv(MOD / f"{model}_{fs.lower()}_oof.csv.gz")
    assert (o["IDpol"].to_numpy() == tr["IDpol"].to_numpy()).all()
    return o["oof_rate"].to_numpy()


# Tree models are saved with joblib, the GLM as coefficients + spline knots in JSON. The category encoders are not
# saved because they are rebuilt the same way from the training data.
def save_model(mdl: "Fitted", model: str, fs: str) -> None:
    import joblib
    out = MOD / "final_models"
    out.mkdir(exist_ok=True)
    if model == "glm":
        knots = {"drivage": mdl.d.sp_d.bsplines_[0].t.tolist(), "vehage": mdl.d.sp_v.bsplines_[0].t.tolist()}
        (out / f"glm_{fs}.json").write_text(json.dumps({"terms": [mdl.d.names[i] for i in mdl.keep],
                                                         "coefficients": mdl.fit.params.tolist(), "spline_knots": knots,
                                                         "reference_levels": {k: str(v) for k, v in mdl.d.ref.items()}}))
    else:
        joblib.dump(mdl.m, out / f"{model}_{fs}.joblib", compress=3)


# cut points of the exposure-weighted deciles of the out-of-fold rates (used to group the test set)
def decile_edges(rate: np.ndarray, e: np.ndarray) -> np.ndarray:
    order = np.argsort(rate, kind="stable")
    cum = np.cumsum(e[order]) / e.sum()
    dec = np.empty(len(rate), dtype=int)
    dec[order] = np.minimum((cum * 10).astype(int), 9) + 1
    return np.array([rate[dec == d].max() for d in range(1, 10)])


def test() -> None:
    tr, te = load()
    fz = frozen()
    # the test set has already been scored once; don't redo it by accident
    if (MOD / "final_test_summary.json").exists() and "--rerun" not in sys.argv:
        sys.exit("final_test_summary.json exists: the test set was already scored; pass --rerun to reproduce it")
    assert "frozen_at" in fz, "freeze first"
    y_te, e_te = te["ClaimNb"].to_numpy(float), te["Exposure"].to_numpy(float)
    const = tr["ClaimNb"].sum() / tr["Exposure"].sum()
    perf = [{"model": "Constant rate", "feature_set": "-", "test_deviance": score(te, np.full(len(te), const)),
             "test_o_p": y_te.sum() / (const * e_te).sum()}]
    dec_rows, reg_rows, preds = [], [], {"IDpol": te["IDpol"].to_numpy()}
    t0 = time.time()
    for model in MODELS:
        for fs in ("FS1", "FS2", "FS3"):
            mdl = Fitted(model, fs, fz["models"][f"{model}_{fs}"], tr)
            rate = mdl.predict(te)
            save_model(mdl, model, fs)
            del mdl
            gc.collect()
            preds[f"{model}_{fs}"] = rate
            pred = rate * e_te
            o_p = y_te.sum() / pred.sum()
            lo, hi = garwood(y_te.sum(), pred.sum())
            perf.append({"model": MODELS[model], "feature_set": fs, "test_deviance": score(te, rate), "test_o_p": o_p,
                         "test_o_p_lo": lo, "test_o_p_hi": hi, "cv_deviance": fz["cv_deviance"][f"{model}_{fs}"]})
            edges = decile_edges(oof_rates(model, fs, tr), tr["Exposure"].to_numpy(float))
            dec = np.searchsorted(edges, rate, side="left") + 1
            g = pd.DataFrame({"dec": dec, "o": y_te, "p": pred, "e": e_te, "Region": te["Region"]})
            for q, s in g.groupby("dec"):
                lo, hi = garwood(s["o"].sum(), s["p"].sum())
                dec_rows.append({"model": MODELS[model], "feature_set": fs, "decile": q, "policy_years": s["e"].sum(),
                                 "observed": s["o"].sum(), "predicted": s["p"].sum(),
                                 "obs_rate_100py": 100 * s["o"].sum() / s["e"].sum(),
                                 "pred_rate_100py": 100 * s["p"].sum() / s["e"].sum(),
                                 "o_p": s["o"].sum() / s["p"].sum(), "o_p_lo": lo, "o_p_hi": hi})
            for r, s in g.groupby("Region"):
                lo, hi = garwood(s["o"].sum(), s["p"].sum())
                reg_rows.append({"model": MODELS[model], "feature_set": fs, "Region": r, "policy_years": s["e"].sum(),
                                 "observed": s["o"].sum(), "predicted": s["p"].sum(), "o_p": s["o"].sum() / s["p"].sum(),
                                 "o_p_lo": lo, "o_p_hi": hi})
            print(f"test {model} {fs}: deviance {perf[-1]['test_deviance']:.6f} O/P {o_p:.3f} [{time.time() - t0:.0f}s]", flush=True)
    perf = pd.DataFrame(perf)
    bench = perf.loc[0, "test_deviance"]
    perf["test_reduction_pct"] = 100 * (1 - perf["test_deviance"] / bench)
    perf["test_rank"] = perf["test_deviance"].rank().astype(int)
    perf.to_csv(TAB / "final_test_performance.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(TAB / "final_test_calibration_deciles.csv", index=False)
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(TAB / "final_test_calibration_regions.csv", index=False)
    reg["outside_10"] = (reg["o_p"] < 0.9) | (reg["o_p"] > 1.1)
    reg["ci_excludes_1"] = (reg["o_p_lo"] > 1) | (reg["o_p_hi"] < 1)
    reg.groupby(["model", "feature_set"]).agg(regions_outside_10pct=("outside_10", "sum"),
                                              regions_ci_excludes_1=("ci_excludes_1", "sum"),
                                              mean_abs_dev=("o_p", lambda s: float((s - 1).abs().mean()))).reset_index().to_csv(
        TAB / "final_test_calibration_regions_summary.csv", index=False)
    pd.DataFrame(preds).to_csv(MOD / "final_test_predictions.csv.gz", index=False)

    # sensitivity analyses (main feature set, frozen settings), same original test records
    sens = []
    variants = {"Main analysis": (tr, False),
                "Without policies with more than five claims": (tr[tr["ClaimNb"] <= 5], False),
                "Without policy IDs at or below 24,500": (tr[tr["IDpol"] > 24_500], False),
                "Without BonusMalus": (tr, True),
                # exploratory extra check: unusual ages (VehAge > 50, DrivAge 100)
                "Exploratory: without vehicle ages above 50 and driver age 100": (
                    tr[(tr["VehAge"] <= 50) & (tr["DrivAge"] < 100)], False)}
    for model in MODELS:
        for name, (sub, drop_bm) in variants.items():
            if name == "Main analysis":
                rate = preds[f"{model}_FS2"]
            else:
                mdl = Fitted(model, "FS2", fz["models"][f"{model}_FS2"], sub.reset_index(drop=True), drop_bm=drop_bm)
                rate = mdl.predict(te)
                del mdl
                gc.collect()
            sens.append({"model": MODELS[model], "variant": name, "training_records": len(sub),
                         "test_deviance": score(te, rate), "test_o_p": y_te.sum() / (rate * e_te).sum()})
            print(f"sensitivity {model} {name}: {sens[-1]['test_deviance']:.6f} [{time.time() - t0:.0f}s]", flush=True)
    sens = pd.DataFrame(sens)
    sens["test_reduction_pct"] = 100 * (1 - sens["test_deviance"] / bench)
    sens.to_csv(TAB / "final_sensitivity.csv", index=False)
    (MOD / "final_test_summary.json").write_text(json.dumps(
        {"scored_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "frozen_at": fz["frozen_at"], "test_records": len(te),
         "test_claims": int(y_te.sum()), "test_policy_years": float(e_te.sum()), "constant_rate": float(const)}, indent=2))
    pd.set_option("display.width", 200)
    print(perf.round(6).to_string(index=False))
    print(sens.round(6).to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "freeze":
        freeze()
    elif mode == "cvextras":
        cvextras()
    elif mode == "test":
        test()
    else:
        sys.exit("usage: python scripts/11_final_evaluation.py freeze | cvextras | test [--rerun]")
