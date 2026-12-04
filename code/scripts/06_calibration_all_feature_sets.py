"""Out-of-fold calibration of the GLM for all three feature sets, by risk decile and by region.
No refitting: it reads the CV predictions that 03_glm.py saved in outputs/models/cv_checkpoints/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
LABEL = {"FS1": "No Region", "FS2": "Region indicators", "FS3": "Commuting + income"}


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "modeling_data.csv.gz",
                     usecols=["IDpol", "partition", "fold", "ClaimNb", "Exposure", "Region"])
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    knots = json.loads((MOD / "glm_summary.json").read_text())["selected_knots"]
    dec_rows, edge_rows, reg_rows = [], [], []
    for fs, k in knots.items():
        rate = np.load(MOD / "cv_checkpoints" / f"{fs}_k{k}_oof.npy")
        assert len(rate) == len(tr)
        e = tr["Exposure"].to_numpy()
        # exposure-weighted deciles of the model's own out-of-fold rate
        order = np.argsort(rate, kind="stable")
        cum = np.cumsum(e[order]) / e.sum()
        dec = np.empty(len(tr), dtype=int)
        dec[order] = np.minimum((cum * 10).astype(int), 9) + 1
        # cut points = largest predicted rate in deciles 1-9, saved so the test set is split into the same risk groups
        for d in range(1, 10):
            edge_rows.append({"feature_set": fs, "knots": k, "decile": d, "upper_rate_edge": float(rate[dec == d].max())})
        g = pd.DataFrame({"dec": dec, "obs": tr["ClaimNb"], "pred": rate * e, "e": e, "Region": tr["Region"]})
        for d, s in g.groupby("dec"):
            dec_rows.append({"feature_set": fs, "model": LABEL[fs], "decile": d, "policy_years": s["e"].sum(),
                             "observed_claims": s["obs"].sum(), "predicted_claims": s["pred"].sum(),
                             "obs_rate_100py": 100 * s["obs"].sum() / s["e"].sum(),
                             "pred_rate_100py": 100 * s["pred"].sum() / s["e"].sum(),
                             "o_p": s["obs"].sum() / s["pred"].sum()})
        for r, s in g.groupby("Region"):
            o, p = s["obs"].sum(), s["pred"].sum()
            lo = stats.chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
            hi = stats.chi2.ppf(0.975, 2 * o + 2) / 2
            reg_rows.append({"feature_set": fs, "model": LABEL[fs], "Region": r, "policy_years": s["e"].sum(),
                             "observed_claims": o, "predicted_claims": p, "o_p": o / p, "o_p_lo": lo / p, "o_p_hi": hi / p})
    pd.DataFrame(dec_rows).to_csv(TAB / "glm_calibration_deciles_all_fs.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(TAB / "glm_decile_edges_for_test.csv", index=False)
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(TAB / "glm_calibration_regions_all_fs.csv", index=False)
    piv = reg.pivot_table(index="Region", columns="feature_set", values="o_p")
    spread = piv.apply(lambda c: pd.Series({"min": c.min(), "max": c.max(),
                                            "mean_abs_dev": (c - 1).abs().mean(),
                                            "n_outside_10pct": int(((c < 0.9) | (c > 1.1)).sum())}))
    spread.to_csv(TAB / "glm_calibration_regions_spread.csv")
    print(pd.DataFrame(dec_rows).pivot_table(index="decile", columns="feature_set", values="o_p").round(3).to_string())
    print(spread.round(3).to_string())


if __name__ == "__main__":
    main()
