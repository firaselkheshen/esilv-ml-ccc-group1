import json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import skore
from skore import Project

ROOT = Path(__file__).resolve().parents[1]
P = dict(learning_rate=0.05, max_iter=500, max_leaf_nodes=63,
         l2_regularization=0.1, early_stopping=True,
         n_iter_no_change=20, validation_fraction=0.1)
DROP = {"_p","patient_id","cohort","gene","rater_id","Index","target"}

def featurise(df, y_ser=None):
    df = df.copy().reset_index(drop=True)
    df["tsd"] = df["age"] - df["age_at_diagnosis"]
    for c in ["on","off","ledd","time_since_intake_on","time_since_intake_off"]:
        df[f"{c}_na"] = df[c].isna().astype(np.int8)
    df["off_m_on"] = df["off"] - df["on"]
    df["pk_on"]  = df["ledd"] * np.exp(-0.5 * df["time_since_intake_on"].clip(0))
    df["pk_off"] = df["ledd"] * np.exp(-0.5 * df["time_since_intake_off"].clip(0))
    df["pk_diff"] = df["pk_on"] - df["pk_off"]
    df["_p"] = df["patient_id"].values
    for c in ["off","on"]:
        g = df.groupby("_p")[c]
        df[f"pt_{c}_mean"] = g.transform("mean")
        df[f"pt_{c}_std"]  = g.transform("std")
        df[f"pt_{c}_min"]  = g.transform("min")
        df[f"pt_{c}_max"]  = g.transform("max")
        df[f"pt_{c}_n"]    = g.transform("count")
    df["pt_nv"] = df.groupby("_p")["age"].transform("count")
    df = df.sort_values(["_p","age"]).reset_index(drop=True)
    sp = df["_p"] == df["_p"].shift(1)
    sn = df["_p"] == df["_p"].shift(-1)
    for c in ["off","on"]:
        df[f"prev_{c}"] = np.where(sp, df[c].shift(1),  np.nan)
        df[f"next_{c}"] = np.where(sn, df[c].shift(-1), np.nan)
    df["prev_gap"]    = np.where(sp, df["age"]-df["age"].shift(1),  np.nan)
    df["next_gap"]    = np.where(sn, df["age"].shift(-1)-df["age"], np.nan)
    df["vrank"]       = df.groupby("_p").cumcount()+1
    df["t_first"]     = df["age"] - df.groupby("_p")["age"].transform("first")
    if y_ser is not None:
        res = df["off"] - y_ser.values
        ro  = res.groupby(df["rater_id"]).mean()
        df["rater_off"] = df["rater_id"].map(ro).fillna(res.mean())
    else:
        df["rater_off"] = 0.0
    return df.drop(columns=[c for c in df.columns if c in DROP]).select_dtypes(include=[np.number])

vis  = pd.read_csv(ROOT/"data"/"X_train.csv").merge(pd.read_csv(ROOT/"data"/"y_train.csv"), on="Index")
y    = vis["target"]
grps = vis["patient_id"]
vis_X = vis.drop(columns=["Index","target"])

folds = []
for fold,(ti,vi) in enumerate(GroupKFold(5).split(vis_X, y, groups=grps)):
    Xf = featurise(vis_X.iloc[ti].reset_index(drop=True), y.iloc[ti].reset_index(drop=True))
    Xv = featurise(vis_X.iloc[vi].reset_index(drop=True)).reindex(columns=Xf.columns, fill_value=np.nan)
    p  = np.mean([HistGradientBoostingRegressor(**P,random_state=s).fit(Xf,y.iloc[ti]).predict(Xv) for s in range(3)],axis=0)
    r  = np.sqrt(np.mean((y.iloc[vi].values-p)**2))
    folds.append(r); print(f"Fold {fold}: {r:.4f}")

m,s = np.mean(folds), np.std(folds)
print(f"\n[14_tuning] {m:.4f} +/- {s:.4f}  (baseline 4.3445)")

cfg = json.loads((ROOT/".skore").read_text())
os.environ["SKORE_HUB_API_KEY"]=cfg["api_key"]; os.environ["SKORE_HUB_URI"]=cfg["hub_url"]
skore.login()
Xa = featurise(vis_X.reset_index(drop=True), y.reset_index(drop=True))
project = Project(name="bobathon-esilv", mode="hub", workspace=cfg["workspace"])
project.put("14_tuning", skore.evaluate(HistGradientBoostingRegressor(**P,random_state=0), Xa, y))
print("Hub pushed.")

models = [HistGradientBoostingRegressor(**P,random_state=s).fit(Xa,y) for s in range(3)]
Xt = featurise(pd.read_csv(ROOT/"data"/"X_test.csv").drop(columns=["Index"],errors="ignore").reset_index(drop=True)).reindex(columns=Xa.columns,fill_value=np.nan)
preds = np.mean([m.predict(Xt) for m in models],axis=0)
sub = pd.read_csv(ROOT/"data"/"sample_submission.csv"); sub["target"]=preds
sub.to_csv(ROOT/"submissions"/"14_tuning.csv",index=False)
print(f"Done. RMSE {m:.4f}, submission mean={preds.mean():.2f}")
