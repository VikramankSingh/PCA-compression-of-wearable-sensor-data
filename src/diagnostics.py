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
meta = pd.read_pickle("data/processed/meta_labeled.pkl")
groups = meta["subject"].to_numpy()

# 1. Is the old label driven by subject? (share of 'efficient' per subject/activity)
print("Old label: share efficient per subject (rows) x activity (cols)")
print(meta.pivot_table(index="subject", columns="activity_id",
                       values="efficient", aggfunc="mean").round(2).to_string())

# 2. New label: median split within each (subject, activity)
med = meta.groupby(["subject", "activity_id"])["E"].transform("median")
meta["efficient_v2"] = (meta["E"] > med).astype(int)
y = meta["efficient_v2"].to_numpy()
meta.to_pickle("data/processed/meta_labeled_v2.pkl")

# 3. Clustering with the new label
Z = StandardScaler().fit_transform(X)
T = PCA(n_components=0.95).fit_transform(Z)
aris = []
for aid in sorted(meta["activity_id"].unique()):
    m = (meta["activity_id"] == aid).to_numpy()
    km = KMeans(2, n_init=10, random_state=42).fit(T[m])
    aris.append(adjusted_rand_score(y[m], km.labels_))
print("\nNew label: mean ARI =", round(float(np.mean(aris)), 3),
      "| per activity:", np.round(aris, 3))

# 4. Classifiers: raw vs PCA, with and without the columns the label is built from
leak_cols = [c for c in X.columns if "acc16" in c and c.endswith("_std")]
sets = {"all features": X, "without label-source cols": X.drop(columns=leak_cols)}
models = {"LogReg": lambda: LogisticRegression(max_iter=2000),
          "RandForest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)}
res = []
for sname, Xs in sets.items():
    for mname, mk in models.items():
        for fname, steps in {"raw": [StandardScaler()],
                             "PCA 95%": [StandardScaler(), PCA(n_components=0.95)]}.items():
            pred = cross_val_predict(make_pipeline(*steps, mk()), Xs, y,
                                     groups=groups, cv=LeaveOneGroupOut())
            res.append({"set": sname, "model": mname, "features": fname,
                        "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred)})
            print("done", sname, mname, fname)
out = pd.DataFrame(res).round(3)
print(out.to_string(index=False))
out.to_csv("outputs/classifier_metrics_v2.csv", index=False)