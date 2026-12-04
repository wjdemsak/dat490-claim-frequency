"""Grouped bootstrap for the test-set deviance differences between models (2,000 resamples, percentile 95% intervals).
No refitting: uses the saved test predictions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
B, SEED = 2000, 490


# Poisson unit deviance of the rate y = N/e against mu (per unit of exposure)
def unit_dev(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2 * (t - (y - mu))


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "processed" / "modeling_data.csv.gz")
    tr = df[df["partition"].eq("train")]
    te = df[df["partition"].eq("test")].reset_index(drop=True)
    pr = pd.read_csv(MOD / "final_test_predictions.csv.gz")
    assert (pr["IDpol"].to_numpy() == te["IDpol"].to_numpy()).all()
    e = te["Exposure"].to_numpy(float)
    y = te["ClaimNb"].to_numpy(float) / e
    const = tr["ClaimNb"].sum() / tr["Exposure"].sum()
    cols = [c for c in pr.columns if c != "IDpol"]
    dev = {c: e * unit_dev(y, pr[c].to_numpy()) for c in cols}
    dev["constant"] = e * unit_dev(y, np.full(len(te), const))
    # resample whole risk groups (the unit of the train/test split), not single policies
    g = pd.factorize(te["risk_group"])[0]
    G = g.max() + 1
    sum_e = np.bincount(g, weights=e, minlength=G)
    sums = {k: np.bincount(g, weights=v, minlength=G) for k, v in dev.items()}
    point = {k: v.sum() / e.sum() for k, v in dev.items()}
    rng = np.random.default_rng(SEED)
    boots = {k: np.empty(B) for k in dev}
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)       # how often each group is drawn
        den = (w * sum_e).sum()
        for k in dev:
            boots[k][b] = (w * sums[k]).sum() / den
    comps = [("hgb_FS2", "rf_FS2"), ("hgb_FS2", "glm_FS2"), ("rf_FS2", "glm_FS2"),
             ("hgb_FS1", "rf_FS1"), ("hgb_FS3", "rf_FS3"),
             ("hgb_FS1", "glm_FS1"), ("rf_FS1", "glm_FS1"), ("hgb_FS3", "glm_FS3"), ("rf_FS3", "glm_FS3"),
             ("glm_FS2", "glm_FS1"), ("rf_FS2", "rf_FS1"), ("hgb_FS2", "hgb_FS1"),
             ("glm_FS3", "glm_FS1"), ("rf_FS3", "rf_FS1"), ("hgb_FS3", "hgb_FS1"),
             ("glm_FS3", "glm_FS2"), ("rf_FS3", "rf_FS2"), ("hgb_FS3", "hgb_FS2"),
             ("glm_FS2", "constant"), ("rf_FS2", "constant"), ("hgb_FS2", "constant")]
    rows = []
    for a, b2 in comps:
        d = boots[a] - boots[b2]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"comparison": f"{a} - {b2}", "difference": point[a] - point[b2], "ci_lo": lo, "ci_hi": hi,
                     "share_negative": float((d < 0).mean()), "clear": bool(hi < 0 or lo > 0)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "final_test_bootstrap_differences.csv", index=False)
    (MOD / "final_test_bootstrap.json").write_text(json.dumps({"resamples": B, "unit": "test risk group",
                                                               "groups": int(G), "seed": SEED}, indent=2))
    pd.set_option("display.width", 200)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
