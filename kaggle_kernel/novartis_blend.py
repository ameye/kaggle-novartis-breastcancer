# Novartis - Breast Cancer Progression Prediction — Day-99 landmark survival blend
# Feature builder (copied from the project repository) + XGBoost Cox/AFT rank-average ensemble.
# Local 5-fold CV (train STUDYTYPE=2, pooled OOF Harrell C): XGB-Cox 0.613, XGB-AFT 0.612,
# their rank blend 0.615. (The local 5-model blend with Coxnet/RSF/GBSA reaches 0.622 but
# those libraries are not in the offline Kaggle CPU image.)
"""Patient-level feature engineering for the Novartis breast-cancer competition.

Inputs:  data/train.csv, data/test.csv and the train/ + test/ longitudinal tables
Outputs: pandas DataFrame indexed by USUBJID with:
           - all baseline columns from train.csv / test.csv (without targets)
           - engineered longitudinal features from VS, ECOG, ECG, QS1, QS2
           - engineered prior-therapy features from PriorMED, PriorRAD, PriorSUR

The same code path is used for train and test so the feature order cannot drift.
Longitudinal aggregations use only records with day <= 99 (the landmark).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]
DAY_COL = {"VS": "VSTESTDAY", "ECOG": "ECOGDAY", "ECG": "ECGDAY", "QS1": "QSDAY", "QS2": "QSDAY"}


def _safe_slope(x, t):
    if len(x) < 2 or np.all(t == t[0]):
        return np.nan
    return float(np.polyfit(t, x, 1)[0])


def _agg_long(df: pd.DataFrame, time_col: str, value_cols: list[str], prefix: str):
    """Per-patient longitudinal aggregations: last/first/mean/min/max/std/slope/change."""
    out = {}
    for v in value_cols:
        if v not in df.columns:
            continue
        sub = df[["USUBJID", time_col, v]].dropna(subset=[v]).sort_values(["USUBJID", time_col])
        g = sub.groupby("USUBJID")[v]
        feats = {
            f"{prefix}_{v}_first": g.first(),
            f"{prefix}_{v}_last": g.last(),
            f"{prefix}_{v}_mean": g.mean(),
            f"{prefix}_{v}_min": g.min(),
            f"{prefix}_{v}_max": g.max(),
            f"{prefix}_{v}_std": g.std(),
            f"{prefix}_{v}_n": g.size(),
        }
        # baseline = last value recorded on or before day 0, else first value
        pre = sub[sub[time_col] <= 0].groupby("USUBJID")[v].last()
        feats[f"{prefix}_{v}_base"] = pre
        agg = pd.DataFrame(feats)
        agg[f"{prefix}_{v}_base"] = agg[f"{prefix}_{v}_base"].fillna(agg[f"{prefix}_{v}_first"])
        agg[f"{prefix}_{v}_change"] = agg[f"{prefix}_{v}_last"] - agg[f"{prefix}_{v}_base"]
        # slope per 100 days
        var = sub.groupby("USUBJID").apply(
            lambda d: _safe_slope(d[v].to_numpy(dtype=float), d[time_col].to_numpy(dtype=float)),
            include_groups=False,
        )
        agg[f"{prefix}_{v}_slope100"] = var * 100.0
        # last assessment day relative to Day 99
        lastday = sub.groupby("USUBJID")[time_col].last()
        agg[f"{prefix}_{v}_lastday"] = lastday
        agg[f"{prefix}_{v}_since_last"] = 99.0 - lastday
        for c in agg.columns:
            out[c] = agg[c]
    return pd.DataFrame(out)


def _prior_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = {}
    # ---- Prior systemic therapy
    pm = tables["PriorMED"].copy()
    if len(pm):
        g = pm.groupby("USUBJID")
        out["PM_n"] = g.size()
        out["PM_n_unique_drug"] = g["PTMEDNAM"].nunique()
        for k in sorted(pm["PTMEDNAM"].dropna().unique()):
            out[f"PM_drug_{int(k)}_n"] = pm[pm["PTMEDNAM"] == k].groupby("USUBJID").size()
        out["PM_any_prior"] = 1.0
        for s in sorted(pm["PTMEDSET"].dropna().unique()):
            out[f"PM_set_{int(s)}_n"] = pm[pm["PTMEDSET"] == s].groupby("USUBJID").size()
        for b in [1, 2, 3, 4]:
            out[f"PM_bresp_{b}_n"] = pm[pm["PTMEDBRESP"] == b].groupby("USUBJID").size()
        out["PM_reas_prog_n"] = pm[pm["PTMEDREAS"] == 1].groupby("USUBJID").size()
        out["PM_reas_nonprog_n"] = pm[pm["PTMEDREAS"] == 2].groupby("USUBJID").size()
        # recency: days since most recent regimen end (negative = before baseline)
        out["PM_last_end_day"] = g["PTMEDENDDAY"].max()
        out["PM_since_last_end"] = -out["PM_last_end_day"]
        out["PM_first_start_day"] = g["PTMEDSTARTDAY"].min()
        out["PM_duration_max"] = g.apply(lambda d: (d["PTMEDENDDAY"] - d["PTMEDSTARTDAY"]).max(), include_groups=False)
        out["PM_n_missing_end"] = pm["PTMEDENDDAY"].isna().groupby(pm["USUBJID"]).sum()
    # ---- Prior radiotherapy
    pr = tables["PriorRAD"].copy()
    if len(pr):
        g = pr.groupby("USUBJID")
        out["PR_n"] = g.size()
        out["PR_any"] = 1.0
        for s in sorted(pr["RADIOSET"].dropna().unique()):
            out[f"PR_set_{int(s)}_n"] = pr[pr["RADIOSET"] == s].groupby("USUBJID").size()
        for l in sorted(pr["RADIOLOC"].dropna().unique()):
            out[f"PR_loc_{int(l)}_n"] = pr[pr["RADIOLOC"] == l].groupby("USUBJID").size()
        out["PR_last_end_day"] = g["RADIOENDDAY"].max()
        out["PR_since_last_end"] = -out["PR_last_end_day"]
    # ---- Prior surgery
    ps = tables["PriorSUR"].copy()
    if len(ps):
        g = ps.groupby("USUBJID")
        out["PS_n"] = g.size()
        out["PS_any"] = 1.0
        for s in sorted(ps["SURGERYRESIDIS"].dropna().unique()):
            out[f"PS_residis_{int(s)}_n"] = ps[ps["SURGERYRESIDIS"] == s].groupby("USUBJID").size()
        out["PS_last_day"] = g["SURGERYDAY"].max()
        out["PS_since_last"] = -out["PS_last_day"]
    return pd.DataFrame(out)


def _ecog_features(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    if len(df):
        g = df.groupby("USUBJID")["ECOG"]
        out["ECOG_first"] = g.first()
        out["ECOG_last"] = g.last()
        out["ECOG_max"] = g.max()
        out["ECOG_mean"] = g.mean()
        out["ECOG_n"] = g.size()
        out["ECOG_any_ge2"] = df.assign(f=(df["ECOG"] >= 2).astype(float)).groupby("USUBJID")["f"].max()
        out["ECOG_any_ge1"] = df.assign(f=(df["ECOG"] >= 1).astype(float)).groupby("USUBJID")["f"].max()
        out["ECOG_worsened"] = (out["ECOG_last"] - out["ECOG_first"]).clip(lower=0) > 0
        out["ECOG_worsened"] = out["ECOG_worsened"].astype(float)
        out["ECOG_change"] = out["ECOG_last"] - out["ECOG_first"]
        out["ECOG_lastday"] = df.sort_values(["USUBJID", "ECOGDAY"]).groupby("USUBJID")["ECOGDAY"].last()
    return pd.DataFrame(out)


def _css_features(df: pd.DataFrame) -> pd.DataFrame:
    """QS1 / QS2 extra: ever-worsened, mean of available, last day."""
    out = {}
    if len(df):
        g = df.groupby("USUBJID")["QSDAY"]
        out["QS_lastday"] = g.max()
        out["QS_n"] = g.size()
    return pd.DataFrame(out)


def build_patient_table(root: str | Path, split: str) -> pd.DataFrame:
    """Build the patient-level table (features only, no targets) for one split."""
    root = Path(root)
    base = pd.read_csv(root / f"{split}.csv", low_memory=False)
    tables = {t: pd.read_csv(root / split / f"{t}.csv", low_memory=False) for t in TABLES}
    parts = [base.set_index("USUBJID")]

    for t in ["VS", "ECG", "QS1", "QS2"]:
        df = tables[t]
        if len(df):
            dcol = DAY_COL[t]
            df = df[df[dcol] <= 99].copy()
            vcols = [c for c in df.columns if c not in ("USUBJID", dcol)]
            parts.append(_agg_long(df, dcol, vcols, t))
    parts.append(_ecog_features(tables["ECOG"]))
    parts.append(_css_features(pd.concat([tables["QS1"], tables["QS2"]], axis=0, ignore_index=True)))

    # coverage indicators (1 = patient has at least one record in the table)
    for t in TABLES:
        s = tables[t].groupby("USUBJID").size().gt(0).astype(float).rename(f"has_{t}")
        parts.append(s.to_frame())
    parts.append(_prior_features(tables))

    out = pd.concat(parts, axis=1)
    # Harmonise: baseline columns come from base; engineered columns may be missing patients (no record)
    out = out.reindex(base["USUBJID"].to_numpy())
    out.index.name = "USUBJID"
    # Patients absent from a prior-therapy table have zero regimens (not unknown): fill count-type
    # columns with 0; timing columns stay NaN and are covered by the has_Prior* indicators.
    prior_count_cols = [c for c in out.columns
                        if c.startswith(("PM_", "PR_", "PS_"))
                        and (c.endswith("_n") or c in ("PM_any_prior", "PR_any", "PS_any"))]
    out[prior_count_cols] = out[prior_count_cols].fillna(0.0)
    # Structural blanks in event-count blocks: blank SOC/HLG means zero coded events where the
    # parent count is zero. Keep them NaN where the parent count is >0 (uncoded rare terms).
    for pre, cnt in [("SAESOC_", "SAECOUNT"), ("SAEHLG_", "SAECOUNT"),
                     ("CTCSOC_", "CTCCOUNT"), ("CTCHLG_", "CTCCOUNT"),
                     ("MHSOC_", "MHCOUNT"), ("MHHLG_", "MHCOUNT")]:
        cols = [c for c in out.columns if c.startswith(pre)]
        if cols and cnt in out.columns:
            zero_mask = out[cnt].fillna(0) == 0
            out.loc[zero_mask, cols] = out.loc[zero_mask, cols].fillna(0.0)
    return out


def build_datasets(root: str | Path):
    """Return (train_X, y, test_X) with y = DataFrame(PROGRESS, PROGRESSDAY, STUDYTYPE)."""
    root = Path(root)
    tr_base = pd.read_csv(root / "train.csv", low_memory=False)
    y = tr_base.set_index("USUBJID")[["PROGRESS", "PROGRESSDAY", "STUDYTYPE"]].copy()
    train = build_patient_table(root, "train")
    test = build_patient_table(root, "test")
    # Align columns: union, test is the authoritative feature set (no targets)
    feats = [c for c in train.columns if c not in ("PROGRESS", "PROGRESSDAY")]
    test = test.reindex(columns=feats)
    train = train[feats]
    return train, y, test


# =====================================================================================
# Modelling - XGBoost survival:cox + survival:aft rank-average blend
# =====================================================================================
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
SEED = 42
CATS = ["ETHNIC", "AGEGROUP", "STAGEINIT", "STAGEBSL", "HISTGRAD", "MENOSTAT"]


def find_data_root():
    """Locate the competition data dir (train.csv + train/ tables) dynamically."""
    import glob
    cands = sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))
    for c in cands:
        p = Path(c).parent
        if (p / "train").is_dir():
            return p
    raise FileNotFoundError("train.csv not found under /kaggle/input")


def build_design(root):
    X, y, Xte = build_datasets(root)
    Xte = Xte.reindex(columns=X.columns)
    nun = X.nunique(dropna=True)
    keep = nun[nun > 1].index.tolist()
    Xd, Xted = X[keep].copy(), Xte[keep].copy()
    for c in CATS:
        if c not in Xd.columns:
            continue
        cats = sorted(set(Xd[c].dropna().unique()) | set(Xted[c].dropna().unique()))
        dd = pd.get_dummies(pd.Categorical(Xd[c], categories=cats), prefix=c, dummy_na=True)
        dd.index = Xd.index
        dt = pd.get_dummies(pd.Categorical(Xted[c], categories=cats), prefix=c, dummy_na=True)
        dt.index = Xted.index
        Xd = pd.concat([Xd.drop(columns=[c]), dd], axis=1)
        Xted = pd.concat([Xted.drop(columns=[c]), dt.reindex(columns=dd.columns, fill_value=0)], axis=1)
    Xted = Xted.reindex(columns=Xd.columns, fill_value=0)
    return Xd, y, Xted


def main():
    print("xgboost", xgb.__version__, "pandas", pd.__version__, "numpy", np.__version__)
    root = find_data_root()
    print("data root:", root)
    Xd, y, Xted = build_design(root)
    t = y["PROGRESSDAY"].to_numpy(float); e = y["PROGRESS"].to_numpy(int)
    Xv = Xd.to_numpy(float); Xtv = Xted.to_numpy(float)
    print("design", Xv.shape, "test", Xtv.shape)

    params = dict(objective="survival:cox", eval_metric="cox-nloglik", eta=0.03, max_depth=3,
                  subsample=0.8, colsample_bytree=0.4, min_child_weight=10, reg_lambda=2.0,
                  tree_method="hist", seed=SEED)
    # 1) XGBoost survival:cox (higher output = higher hazard/risk)
    dtr = xgb.DMatrix(Xv, label=np.where(e == 1, t, -t), missing=np.nan)
    bst = xgb.train(params, dtr, num_boost_round=400)
    p_xc = bst.predict(xgb.DMatrix(Xtv))

    # 2) XGBoost survival:aft (risk = -predicted survival time)
    dtr2 = xgb.DMatrix(Xv)
    dtr2.set_float_info("label_lower_bound", t.astype(float))
    dtr2.set_float_info("label_upper_bound", np.where(e == 1, t.astype(float), np.inf))
    params2 = dict(params); params2.update(objective="survival:aft", eval_metric="aft-nloglik")
    bst2 = xgb.train(params2, dtr2, num_boost_round=400)
    p_xa = -bst2.predict(xgb.DMatrix(Xtv))

    def rk(a):
        return rankdata(a) / len(a)

    final = 0.5 * rk(p_xc) + 0.5 * rk(p_xa)
    sub = pd.DataFrame({"USUBJID": Xted.index.to_numpy(), "prediction": final})
    ss_path = root / "sample_submission.csv"
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        sub = ss[["USUBJID"]].merge(sub, on="USUBJID", how="left")
        assert sub["prediction"].notna().all(), "missing predictions for test IDs"
    assert len(sub) == len(Xted) and sub["USUBJID"].is_unique
    assert np.isfinite(sub["prediction"]).all()
    sub.to_csv("submission.csv", index=False)
    print(sub.head().to_string(index=False))
    print("wrote submission.csv", sub.shape)


if __name__ == "__main__":
    main()
