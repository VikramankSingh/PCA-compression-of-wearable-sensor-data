import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, silhouette_score, adjusted_rand_score)

X = pd.read_pickle("data/processed/features.pkl")
meta = pd.read_pickle("data/processed/meta_labeled.pkl")
y, groups = meta["efficient"].to_numpy(), meta["subject"].to_numpy()

# ---------- A. clustering inside each activity (unsupervised) ----------
Z = StandardScaler().fit_transform(X)
T = PCA(n_components=0.95).fit_transform(Z)
print("PCs used:", T.shape[1])
rows = []
for aid in sorted(meta["activity_id"].unique()):
    m = (meta["activity_id"] == aid).to_numpy()
    km = KMeans(2, n_init=10, random_state=42).fit(T[m])
    rows.append({"activity": aid, "n": int(m.sum()),
                 "silhouette": silhouette_score(T[m], km.labels_),
                 "ARI_vs_efficiency": adjusted_rand_score(y[m], km.labels_)})
clu = pd.DataFrame(rows).round(3)
print(clu.to_string(index=False))
print("mean ARI:", clu["ARI_vs_efficiency"].mean().round(3))

# ---------- B. supervised check: raw vs PCA, leave-one-subject-out ----------
models = {
    "LogReg": lambda: LogisticRegression(max_iter=2000),
    "RandForest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}
logo = LeaveOneGroupOut()
res = []
for mname, mk in models.items():
    for fname, steps in {"raw (288)": [StandardScaler()],
                         "PCA 95%": [StandardScaler(), PCA(n_components=0.95)]}.items():
        pipe = make_pipeline(*steps, mk())       # scaler + PCA fitted inside each fold
        pred = cross_val_predict(pipe, X, y, groups=groups, cv=logo)
        res.append({"model": mname, "features": fname,
                    "accuracy": accuracy_score(y, pred),
                    "precision": precision_score(y, pred),
                    "recall": recall_score(y, pred),
                    "f1": f1_score(y, pred)})
        print("done", mname, fname)
out = pd.DataFrame(res).round(3)
print(out.to_string(index=False))
clu.to_csv("outputs/cluster_metrics.csv", index=False)
out.to_csv("outputs/classifier_metrics.csv", index=False)