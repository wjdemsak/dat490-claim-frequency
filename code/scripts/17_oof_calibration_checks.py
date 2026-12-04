"""Out-of-fold calibration of the three Region models by exposure band and BonusMalus band (training folds only)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
NAMES = {"glm": "Poisson GLM", "rf": "Random forest", "hgb": "Poisson gradient boosting"}


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "modeling_data.csv.gz")
    tr = df[df["partition"].eq("train")].reset_index(drop=True)
    fz = json.loads((MOD / "frozen_models.json").read_text())["models"]
    e, y = tr["Exposure"].to_numpy(float), tr["ClaimNb"].to_numpy(float)
    bands = {"exposure_band": pd.cut(tr["Exposure"], [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.99, 3]),
             "bonusmalus_band": pd.cut(tr["BonusMalus"], [49, 50, 60, 70, 80, 90, 99, 100, 120, 300])}
    rows = []
    for key, name in NAMES.items():
        if key == "glm":
            rate = np.load(MOD / "cv_checkpoints" / f"FS2_k{fz['glm_FS2']['drivage_knots']}_oof.npy")
        else:
            o = pd.read_csv(MOD / f"{key}_fs2_oof.csv.gz")
            assert (o["IDpol"].to_numpy() == tr["IDpol"].to_numpy()).all()
            rate = o["oof_rate"].to_numpy()
        for var, b in bands.items():
            g = pd.DataFrame({"band": b.astype(str), "o": y, "p": rate * e, "e": e}).groupby("band", sort=False)
            for band, s in g:
                rows.append({"model": name, "variable": var, "band": band, "policy_years": s["e"].sum(),
                             "observed": s["o"].sum(), "predicted": s["p"].sum(), "o_p": s["o"].sum() / s["p"].sum()})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "oof_calibration_by_exposure_bonusmalus.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index=["variable", "band"], columns="model", values="o_p", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
