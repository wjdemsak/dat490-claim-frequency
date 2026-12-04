"""Build the modeling table: freMTPL2freq + the train/test split from our EDA (seed 490) + five grouped CV folds
+ the regional data. Also writes the data summary tables for the report.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EDA = ROOT / "eda"
OUT = ROOT / "data" / "processed"
TAB = ROOT / "outputs" / "tables"
SEED = 490


def summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True).agg(records=("IDpol", "size"), claims=("ClaimNb", "sum"),
                                          policy_years=("Exposure", "sum"))
    g["claims_per_100_py"] = 100 * g["claims"] / g["policy_years"]
    g["zero_claim_pct"] = 100 * df.groupby(by, observed=True)["ClaimNb"].apply(lambda s: (s == 0).mean())
    return g


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    freq = pd.read_csv(RAW / "freMTPL2freq.csv")
    freq["IDpol"] = freq["IDpol"].astype("int64")
    # split from the EDA, reused as is: risk_group = exact match on the nine predictors
    man = pd.read_csv(EDA / "split_manifest.csv.gz")
    meta = json.loads((EDA / "metadata.json").read_text(encoding="utf-8"))
    assert len(freq) == len(man) == meta["audit"]["rows"] == 677_991
    df = freq.merge(man, on="IDpol", how="inner", validate="1:1")
    assert len(df) == len(freq)
    sp = df["partition"].value_counts()
    assert sp["train"] == meta["split"]["train_rows"] == 542_147 and sp["test"] == meta["split"]["test_rows"] == 135_844
    # no risk profile is in both train and test
    assert df.groupby("risk_group")["partition"].nunique().max() == 1

    # Five folds on the training records, grouped by risk profile like the split. They are made once and saved
    # so the GLM and the tree models all use the same folds. Test records keep fold -1.
    df["fold"] = -1
    tr = df.index[df["partition"].eq("train")]
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(gkf.split(tr, groups=df.loc[tr, "risk_group"])):
        df.loc[tr[va], "fold"] = k
    assert df.loc[tr, "fold"].between(0, 4).all()
    assert df.loc[tr].groupby("risk_group")["fold"].nunique().max() == 1

    # join the regional data and check that records, claims and exposure per partition don't change
    reg = pd.read_csv(OUT / "regional_external.csv", dtype={"insee_reg_code": str})
    before = summary(df, "partition")
    df = df.merge(reg[["Region", "insee_reg_code", "nuts2_code", "car_commute_share_2012", "income_2012_eur_per_inh"]],
                  on="Region", how="left", validate="m:1")
    after = summary(df, "partition")
    assert df[["car_commute_share_2012", "income_2012_eur_per_inh"]].notna().all().all()
    pd.testing.assert_frame_equal(before, after)

    df.to_csv(OUT / "modeling_data.csv.gz", index=False, compression="gzip")

    # summary tables for the report
    part = summary(df, "partition").reindex(["train", "test"])
    # only the test record count goes in the table, no test claims
    part.loc["test", ["claims", "policy_years", "claims_per_100_py", "zero_claim_pct"]] = np.nan
    part.to_csv(TAB / "data_partition_summary.csv")
    folds = summary(df[df["partition"].eq("train")], "fold")
    folds.to_csv(TAB / "data_fold_summary.csv")
    regs = summary(df[df["partition"].eq("train")], "Region").join(
        reg.set_index("Region")[["insee_reg_code", "nuts2_code", "car_commute_share_2012", "income_2012_eur_per_inh"]])
    regs.sort_values("insee_reg_code").to_csv(TAB / "data_region_train_summary.csv")
    corr = regs[["claims_per_100_py", "car_commute_share_2012", "income_2012_eur_per_inh"]].corr(method="spearman")
    corr.to_csv(TAB / "data_region_spearman.csv")
    print(part.round(3).to_string())   # test columns are NaN on purpose
    print(folds.round(3).to_string())
    print("train risk groups per fold:", df[df.partition.eq("train")].groupby("fold")["risk_group"].nunique().to_dict())
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()
