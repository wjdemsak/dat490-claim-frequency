"""Supplementary random forest classifier for "at least one claim", with and without SMOTENC oversampling.
Predictors are the original characteristics plus Exposure.
Usage: python scripts/12_smotenc_classifier.py cv | test
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
MOD = ROOT / "outputs" / "models"
CK = MOD / "smotenc_checkpoints"
DATA = ROOT / "data" / "processed" / "modeling_data.csv.gz"
SEED = 490
NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density", "Exposure"]
CAT = ["VehBrand", "VehGas", "Area", "Region"]
RATIOS = [None, 0.10, 0.25]          # None = no resampling (baseline); otherwise minority/majority after SMOTENC
RF = {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 100, "max_features": "sqrt"}


def load(part: str) -> pd.DataFrame:
    df = pd.read_csv(DATA)
    out = df[df["partition"].eq(part)].reset_index(drop=True)
    out["Z"] = (out["ClaimNb"] > 0).astype(int)
    return out


# scaler and encoders, fit on the fitting data only
class Prep:
    def __init__(self, fit: pd.DataFrame):
        num = self._num(fit)
        self.scaler = StandardScaler().fit(num)
        self.ord = OrdinalEncoder(dtype=int).fit(fit[CAT])
        self.n_levels = [len(c) for c in self.ord.categories_]
        self.onehot = OneHotEncoder(categories=[list(range(n)) for n in self.n_levels], sparse_output=False,
                                    dtype=np.float32, handle_unknown="ignore")
        self.onehot.fit(np.zeros((1, len(CAT)), dtype=int))
        self.num_lo, self.num_hi = num.min(axis=0), num.max(axis=0)

    @staticmethod
    def _num(d: pd.DataFrame) -> np.ndarray:
        x = d[NUM].to_numpy(float).copy()
        x[:, NUM.index("Density")] = np.log(x[:, NUM.index("Density")])
        return x

    # SMOTENC input: scaled numeric columns, then integer category codes
    def mixed(self, d: pd.DataFrame) -> np.ndarray:
        return np.hstack([self.scaler.transform(self._num(d)), self.ord.transform(d[CAT])])

    def to_model(self, mixed: np.ndarray) -> np.ndarray:
        k = len(NUM)
        return np.hstack([mixed[:, :k].astype(np.float32), self.onehot.transform(mixed[:, k:].astype(int))])

    # sanity check on the synthetic rows: valid category codes and numbers inside the fitting range
    def check_synthetic(self, mixed: np.ndarray) -> dict:
        k = len(NUM)
        codes = mixed[:, k:]
        valid_codes = all(((codes[:, j] >= 0) & (codes[:, j] < n) & (codes[:, j] == np.round(codes[:, j]))).all()
                          for j, n in enumerate(self.n_levels))
        raw = self.scaler.inverse_transform(mixed[:, :k])
        inside = ((raw >= self.num_lo - 1e-9) & (raw <= self.num_hi + 1e-9)).all(axis=1).mean()
        return {"valid_category_codes": bool(valid_codes), "share_numeric_inside_fit_range": float(inside)}


# SMOTENC only touches the data the forest is fit on; validation folds and the test set are never resampled
def fit_classifier(fit: pd.DataFrame, ratio):
    prep = Prep(fit)
    X, y = prep.mixed(fit), fit["Z"].to_numpy()
    check = None
    if ratio is not None:
        sm = SMOTENC(categorical_features=list(range(len(NUM), len(NUM) + len(CAT))), sampling_strategy=ratio,
                     k_neighbors=5, random_state=SEED)
        Xr, yr = sm.fit_resample(X, y)
        check = prep.check_synthetic(Xr[len(X):])
        check["synthetic_records"] = int(len(Xr) - len(X))
        X, y = Xr, yr
    clf = RandomForestClassifier(**RF, n_jobs=-1, random_state=SEED).fit(prep.to_model(X), y)
    return prep, clf, check


def metrics(z: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp, fp, fn = int((pred & (z == 1)).sum()), int((pred & (z == 0)).sum()), int((~pred & (z == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"average_precision": average_precision_score(z, p), "roc_auc": roc_auc_score(z, p), "threshold": thr,
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "brier": brier_score_loss(z, p), "mean_predicted": float(p.mean()), "observed_rate": float(z.mean())}


def best_threshold(z: np.ndarray, p: np.ndarray) -> float:
    pr, rc, th = precision_recall_curve(z, p)
    f1 = np.where(pr[:-1] + rc[:-1] > 0, 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12), 0)
    return float(th[int(np.argmax(f1))])


def cv() -> None:
    tr = load("train")
    z = tr["Z"].to_numpy()
    CK.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for ratio in RATIOS:
        tag = "none" if ratio is None else f"{ratio:.2f}"
        oof = np.empty(len(tr))
        checks = []
        for f in range(5):
            fit_df, val = tr[tr["fold"] != f], tr[tr["fold"] == f]
            prep, clf, check = fit_classifier(fit_df, ratio)
            oof[val.index] = clf.predict_proba(prep.to_model(prep.mixed(val)))[:, 1]
            if check:
                checks.append({"fold": f, **check})
            del clf
            gc.collect()
            print(f"ratio {tag} fold {f} [{time.time() - t0:.0f}s]", flush=True)
        np.save(CK / f"oof_{tag}.npy", oof)
        # threshold = best out-of-fold F1; isotonic recalibration on the unresampled out-of-fold predictions
        thr = best_threshold(z, oof)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, z)
        cal = iso.predict(oof)
        rows.append({"smotenc_ratio": tag, **metrics(z, oof, thr), "brier_recalibrated": brier_score_loss(z, cal),
                     "mean_predicted_recalibrated": float(cal.mean()), "synthetic_checks": checks})
    res = pd.DataFrame([{k: v for k, v in r.items() if k != "synthetic_checks"} for r in rows])
    res.to_csv(TAB / "smotenc_cv_results.csv", index=False)
    # SMOTENC ratio = best out-of-fold average precision
    best_smote = res[res["smotenc_ratio"].ne("none")].sort_values("average_precision", ascending=False).iloc[0]
    sel = {"baseline": {"smotenc_ratio": None, "threshold": float(res.loc[res["smotenc_ratio"].eq("none"), "threshold"].iloc[0])},
           "smotenc": {"smotenc_ratio": float(best_smote["smotenc_ratio"]), "threshold": float(best_smote["threshold"])},
           "rf": RF, "selection": "SMOTENC ratio by out-of-fold average precision; threshold maximising out-of-fold F1",
           "synthetic_checks": {r["smotenc_ratio"]: r["synthetic_checks"] for r in rows if r["synthetic_checks"]},
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (MOD / "smotenc_frozen.json").write_text(json.dumps(sel, indent=2, default=str))
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))
    print(json.dumps(sel["synthetic_checks"], indent=1))


def test() -> None:
    tr, te = load("train"), load("test")
    sel = json.loads((MOD / "smotenc_frozen.json").read_text())
    z_tr, z_te = tr["Z"].to_numpy(), te["Z"].to_numpy()
    rows = []
    for name, s in (("Random forest classifier", sel["baseline"]), ("Random forest classifier + SMOTENC", sel["smotenc"])):
        ratio = s["smotenc_ratio"]
        tag = "none" if ratio is None else f"{ratio:.2f}"
        prep, clf, check = fit_classifier(tr, ratio)
        p = clf.predict_proba(prep.to_model(prep.mixed(te)))[:, 1]
        oof = np.load(CK / f"oof_{tag}.npy")
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, z_tr)   # unresampled validation data
        cal = iso.predict(p)
        rows.append({"model": name, "smotenc_ratio": tag, **metrics(z_te, p, s["threshold"]),
                     "brier_recalibrated": brier_score_loss(z_te, cal), "mean_predicted_recalibrated": float(cal.mean()),
                     "synthetic_check": json.dumps(check) if check else ""})
        del clf
        gc.collect()
    res = pd.DataFrame(rows)
    res.to_csv(TAB / "smotenc_test_results.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "cv":
        cv()
    elif mode == "test":
        test()
    else:
        sys.exit("usage: python scripts/12_smotenc_classifier.py cv | test")
