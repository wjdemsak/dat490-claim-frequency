"""Score the locked GLMs on the test set. Run once (Nov 1), after CV had fixed every choice (7 driver-age knots).
Refits on all training records, then writes the test deviance and calibration overall, by risk decile and by region.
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
LABEL = {"FS1": "GLM without Region", "FS2": "GLM with Region (main)", "FS3": "GLM with commuting + income"}


def garwood(o: float, p: float) -> tuple[float, float]:
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
    return lo / p, stats.chi2.ppf(0.975, 2 * o + 2) / 2 / p


def main() -> None:
    df = pd.read_csv(glm.DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    te = df[df["partition"].eq("test")].reset_index(drop=True)
    knots = json.loads((MOD / "glm_summary.json").read_text())["selected_knots"]
    edges = pd.read_csv(TAB / "glm_decile_edges_for_test.csv")
    e_te = te["Exposure"].to_numpy(float)
    y_te = te["ClaimNb"].to_numpy(float)

    const = tr["ClaimNb"].sum() / tr["Exposure"].sum()
    perf = [{"model": "Constant rate (training average)", "feature_set": "-", "knots": None,
             "test_deviance": glm.score(te, np.full(len(te), const)), "test_o_p": y_te.sum() / (const * e_te).sum()}]
    cv = pd.read_csv(TAB / "glm_cv_summary.csv")
    perf[0]["cv_deviance"] = float(cv["benchmark_deviance"].iloc[0])
    dec_rows, reg_rows, preds = [], [], {}
    for fs in ("FS1", "FS2", "FS3"):
        k = knots[fs]
        d = glm.Design(tr, k, fs)
        fit = glm.SkFit(d.transform(tr), tr)
        rate = np.exp(d.transform(te) @ fit.params)
        preds[fs] = rate
        pred = rate * e_te
        perf.append({"model": LABEL[fs], "feature_set": fs, "knots": k,
                     "cv_deviance": float(cv.query("feature_set == @fs and drivage_knots == @k")["pooled_oof_deviance"].iloc[0]),
                     "test_deviance": glm.score(te, rate), "test_o_p": y_te.sum() / pred.sum()})
        cut = edges[edges["feature_set"].eq(fs)].sort_values("decile")["upper_rate_edge"].to_numpy()
        dec = np.searchsorted(cut, rate, side="left") + 1          # same cut points as training out-of-fold deciles
        g = pd.DataFrame({"dec": dec, "o": y_te, "p": pred, "e": e_te, "Region": te["Region"]})
        for q, s in g.groupby("dec"):
            lo, hi = garwood(s["o"].sum(), s["p"].sum())
            dec_rows.append({"feature_set": fs, "decile": q, "records": len(s), "policy_years": s["e"].sum(),
                             "observed": s["o"].sum(), "predicted": s["p"].sum(),
                             "obs_rate_100py": 100 * s["o"].sum() / s["e"].sum(), "pred_rate_100py": 100 * s["p"].sum() / s["e"].sum(),
                             "o_p": s["o"].sum() / s["p"].sum(), "o_p_lo": lo, "o_p_hi": hi})
        for r, s in g.groupby("Region"):
            lo, hi = garwood(s["o"].sum(), s["p"].sum())
            reg_rows.append({"feature_set": fs, "Region": r, "records": len(s), "policy_years": s["e"].sum(),
                             "observed": s["o"].sum(), "predicted": s["p"].sum(), "o_p": s["o"].sum() / s["p"].sum(),
                             "o_p_lo": lo, "o_p_hi": hi})
    perf = pd.DataFrame(perf)
    base = perf.loc[0, "test_deviance"]
    perf["test_reduction_pct"] = 100 * (1 - perf["test_deviance"] / base)
    perf.to_csv(TAB / "test_glm_performance.csv", index=False)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(TAB / "test_glm_calibration_deciles.csv", index=False)
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(TAB / "test_glm_calibration_regions.csv", index=False)
    spread = reg.pivot_table(index="Region", columns="feature_set", values="o_p")
    sig = reg.assign(outside=(reg["o_p_lo"] > 1) | (reg["o_p_hi"] < 1)).pivot_table(index="Region", columns="feature_set",
                                                                                 values="outside", aggfunc="first")
    summ = {"test_records": int(len(te)), "test_claims": int(y_te.sum()), "test_policy_years": float(e_te.sum()),
            "test_rate_100py": float(100 * y_te.sum() / e_te.sum()),
            "regions_outside_10pct": {fs: int(((spread[fs] < 0.9) | (spread[fs] > 1.1)).sum()) for fs in spread},
            "regions_ci_excludes_1": {fs: int(sig[fs].sum()) for fs in sig},
            "mean_abs_dev": {fs: float((spread[fs] - 1).abs().mean()) for fs in spread},
            "note": "GLM test scores from the Nov 1 progress report"}
    (MOD / "test_glm_summary.json").write_text(json.dumps(summ, indent=2))
    pd.DataFrame({"IDpol": te["IDpol"], **{f"rate_{fs}": preds[fs] for fs in preds}}).to_csv(
        MOD / "test_glm_predictions.csv.gz", index=False)

    pd.set_option("display.width", 200)
    print(perf.round(6).to_string(index=False))
    print(dec[dec.feature_set.eq("FS2")][["decile", "policy_years", "observed", "predicted", "o_p", "o_p_lo", "o_p_hi"]].round(3).to_string(index=False))
    print(spread.round(3).to_string())
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
