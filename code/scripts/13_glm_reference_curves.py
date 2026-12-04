"""Main-GLM predictions for a fixed reference driver (one variable changed at a time), plus the rate-ratio table
for the report. Uses the coefficients saved by 03_glm.py.
"""

import importlib.util
import json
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
    names = json.loads((MOD / "glm_fs2_terms.json").read_text())
    beta, V = np.load(MOD / "glm_fs2_params.npy"), np.load(MOD / "glm_fs2_cov_quasi.npy")
    d = glm.Design(tr, 7, "FS2")
    assert d.names == names, "design does not match the saved main GLM"
    ref = {"DrivAge": 45, "VehAge": 5, "BonusMalus": 50, "Density": float(tr["Density"].median()), "VehPower": 6,
           "VehBrand": "B1", "VehGas": "Regular", "Area": "C", "Region": "Centre", "Exposure": 1.0, "ClaimNb": 0,
           "car_commute_share_2012": 0.0, "income_2012_eur_per_inh": 0.0}
    for c in ("VehPower", "VehBrand", "VehGas", "Area", "Region"):
        assert str(d.ref[c]) == str(ref[c]), (c, d.ref[c])            # reference = largest-exposure level

    def predict(var: str, grid) -> pd.DataFrame:
        rows = pd.DataFrame([ref] * len(grid))
        rows[var] = grid
        X = d.transform(rows)
        eta = X @ beta
        se = np.sqrt(np.einsum("ij,jk,ik->i", X, V, X))
        return pd.DataFrame({var: grid, "claims_per_100py": 100 * np.exp(eta),
                             "lo": 100 * np.exp(eta - 1.96 * se), "hi": 100 * np.exp(eta + 1.96 * se)})

    out = {"DrivAge": predict("DrivAge", np.arange(18, 91)), "VehAge": predict("VehAge", np.arange(0, 21)),
           "BonusMalus": predict("BonusMalus", np.arange(50, 126, 5))}
    for k, t in out.items():
        t.to_csv(TAB / f"glm_reference_curve_{k.lower()}.csv", index=False)
    (MOD / "glm_reference_profile.json").write_text(json.dumps(ref, indent=2))

    # selected adjusted rate ratios with 95% intervals (quasi-Poisson), for the report's table
    co = pd.read_csv(TAB / "glm_fs2_coefficients.csv").set_index("term")
    curve = pd.read_csv(TAB / "glm_curve_drivage.csv").set_index("DrivAge")
    veh = pd.read_csv(TAB / "glm_vehage_bands.csv").set_index("band")
    bm = pd.read_csv(TAB / "glm_curve_bonusmalus.csv").set_index("BonusMalus")
    dens = pd.read_csv(TAB / "glm_density_area_profile.csv").set_index("density")
    rows = [("BonusMalus 60 vs 50", *bm.loc[60, ["rate_ratio", "lo", "hi"]]),
            ("BonusMalus 100 vs 50", *bm.loc[100, ["rate_ratio", "lo", "hi"]]),
            ("Driver age 18 vs 45 (same BonusMalus)", *curve.loc[18, ["rate_ratio", "lo", "hi"]]),
            ("Driver age 25 vs 45 (same BonusMalus)", *curve.loc[25, ["rate_ratio", "lo", "hi"]]),
            ("Driver age 65 vs 45 (same BonusMalus)", *curve.loc[65, ["rate_ratio", "lo", "hi"]]),
            ("Vehicle age 13-15 vs 5-6 years (bands)", *veh.loc["13-15", ["rate_ratio", "lo", "hi"]]),
            ("Vehicle age 20-24 vs 5-6 years (bands)", *veh.loc["20-24", ["rate_ratio", "lo", "hi"]]),
            ("Diesel vs regular fuel", *co.loc["VehGas[Diesel]", ["rate_ratio", "rr_lo", "rr_hi"]]),
            ("Vehicle power 4 vs 6", *co.loc["VehPower[4]", ["rate_ratio", "rr_lo", "rr_hi"]]),
            ("Vehicle power 11 vs 6", *co.loc["VehPower[11]", ["rate_ratio", "rr_lo", "rr_hi"]]),
            ("Vehicle brand B12 vs B1", *co.loc["VehBrand[B12]", ["rate_ratio", "rr_lo", "rr_hi"]]),
            ("Density 5,000 vs 300 per km2 (with Area)", *dens.loc[5000, ["rr_vs_density_300", "lo", "hi"]]),
            ("Density 10 vs 300 per km2 (with Area)", *dens.loc[10, ["rr_vs_density_300", "lo", "hi"]])]
    reg = co[co.index.str.startswith("Region[")]
    for t in (reg["rate_ratio"].idxmin(), reg["rate_ratio"].idxmax()):
        rows.append((f"Region {t[7:-1]} vs Centre", *co.loc[t, ["rate_ratio", "rr_lo", "rr_hi"]]))
    rr = pd.DataFrame(rows, columns=["comparison", "rate_ratio", "lo", "hi"])
    rr.to_csv(TAB / "glm_selected_rate_ratios.csv", index=False)
    print(json.dumps(ref, indent=1))
    print(rr.round(3).to_string(index=False))
    print(out["DrivAge"].query("DrivAge in [18, 25, 45, 65, 85]").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
