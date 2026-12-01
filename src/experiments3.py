import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, adjusted_rand_score

X = pd.read_pickle("data/processed/features.pkl")
meta = pd.read_pickle("data/processed/meta_labeled_v2.pkl")
groups = meta["subject"].to_numpy()

# ---- v3 label: heart-rate cost relative to what the movement output predicts ----
resid = pd.Series(0.0, index=meta.index)
for _, idx in meta.groupby(["subject", "activity_id"]).groups.items():
    g = meta.loc[idx]
    if len(g) >= 10 and g["output"].std() > 1e-9:
        slope, icpt = np.polyfit(g["output"], g["cost"], 1)
        resid.loc[idx] = g["cost"] - (slope * g["output"] + icpt)
meta["cost_resid"] = resid
med = meta.groupby(["subject", "activity_id"])["cost_resid"].transform("median")
meta["efficient_v3"] = (meta["cost_resid"] < med).astype(int)   # lower cost than expected
y = meta["efficient_v3"].to_numpy()
meta.to_pickle("data/processed/meta_labeled_v3.pkl")

# ---- how different is it from the intensity-only label? ----
omed = meta.groupby(["subject", "activity_id"])["output"].transform("median")
y_out = (meta["output"] > omed).astype(int)
print("v3 agrees with output-only label:", round(float((y == y_out).mean()), 3),
      "(v2 was 0.759; ~0.5 means independent of intensity)")
print("share efficient:", round(float(y.mean()), 3))

# ---- clustering ----
Z = StandardScaler().fit_transform(X)
T = PCA(n_components=0.95).fit_transform(Z)
aris = []
for a in sorted(meta["activity_id"].unique()):
    m = (meta["activity_id"] == a).to_numpy()
    km = KMeans(2, n_init=10, random_state=42).fit(T[m])
    aris.append(adjusted_rand_score(y[m], km.labels_))
print("mean ARI (v3):", round(float(np.mean(aris)), 3), np.round(aris, 3))

# ---- classifiers, leave-one-subject-out ----
models = {"LogReg": lambda: LogisticRegression(max_iter=2000),
          "RandForest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)}
res = []
for mname, mk in models.items():
    for fname, steps in {"raw (288)": [StandardScaler()],
                         "PCA 95%": [StandardScaler(), PCA(n_components=0.95)]}.items():
        pred = cross_val_predict(make_pipeline(*steps, mk()), X, y,
                                 groups=groups, cv=LeaveOneGroupOut())
        res.append({"model": mname, "features": fname,
                    "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred)})
        print("done", mname, fname)
out = pd.DataFrame(res).round(3)
print(out.to_string(index=False))
out.to_csv("outputs/classifier_metrics_v3.csv", index=False)