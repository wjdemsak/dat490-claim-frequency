"""Check whether 9 driver-age knots would beat 7 (the top of our 3/5/7 grid) on the same training folds.
Nine knots was only about 0.0017% better. We kept 7 because the 7-knot GLM had already been scored on the test set.
"""

import gc
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
spec = importlib.util.spec_from_file_location("glm", ROOT / "scripts" / "03_glm.py")
glm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(glm)


def main() -> None:
    df = pd.read_csv(glm.DATA)
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    del df
    base = pd.read_csv(TAB / "glm_cv_summary.csv")
    rows = []
    for fs in ("FS1", "FS2", "FS3"):
        f_pred = MOD / "cv_checkpoints" / f"{fs}_k9_oof.npy"
        if f_pred.exists():
            pred = np.load(f_pred)
        else:
            pred = np.empty(len(tr))
            for f in range(5):
                fit_idx, val_idx = tr.index[tr["fold"] != f], tr.index[tr["fold"] == f]
                d, r = glm.fit_cv(tr.loc[fit_idx], 9, fs)
                pred[val_idx] = glm.predict_rate(d, r, tr.loc[val_idx])
                del d, r
                gc.collect()
            np.save(f_pred, pred)
        k7 = float(base.query("feature_set == @fs and drivage_knots == 7")["pooled_oof_deviance"].iloc[0])
        k9 = glm.score(tr, pred)
        rows.append({"feature_set": fs, "pooled_oof_deviance_k7": k7, "pooled_oof_deviance_k9": k9,
                     "difference_k9_minus_k7": k9 - k7, "relative_change_pct": 100 * (k9 - k7) / k7})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TAB / "cv_glm_knot_edge_check.csv", index=False)


if __name__ == "__main__":
    main()
