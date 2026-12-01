import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import adjusted_rand_score, accuracy_score, f1_score

X = pd.read_pickle("data/processed/features.pkl")
meta = pd.read_pickle("data/processed/meta_labeled_v2.pkl")
y = meta["efficient_v2"].to_numpy()
groups = meta["subject"].to_numpy()
acts = sorted(meta["activity_id"].unique())


def mean_ari(T):
    out = []
    for a in acts:
        m = (meta["activity_id"] == a).to_numpy()
        km = KMeans(2, n_init=10, random_state=42).fit(T[m])
        out.append(adjusted_rand_score(y[m], km.labels_))
    return np.round(out, 3), round(float(np.mean(out)), 3)


# A. global standardisation vs per-subject standardisation (unsupervised, no labels used)
Zg = StandardScaler().fit_transform(X)
Zs = X.groupby(meta["subject"]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).fillna(0)
Tg = PCA(n_components=0.95).fit_transform(Zg)
Ts = PCA(n_components=0.95).fit_transform(Zs.to_numpy())
print("A. global standardisation     ->", mean_ari(Tg))
print("A. per-subject standardisation ->", mean_ari(Ts))
print("   PCs (global / per-subject):", Tg.shape[1], Ts.shape[1])

# B. ablation: remove ALL accelerometer features (the label's source signal)
Xn = X[[c for c in X.columns if "acc" not in c]]
models = {"LogReg": lambda: LogisticRegression(max_iter=2000),
          "RandForest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)}
res = []
for mname, mk in models.items():
    for fname, steps in {"raw": [StandardScaler()],
                         "PCA 95%": [StandardScaler(), PCA(n_components=0.95)]}.items():
        pred = cross_val_predict(make_pipeline(*steps, mk()), Xn, y,
                                 groups=groups, cv=LeaveOneGroupOut())
        res.append({"model": mname, "features": fname,
                    "accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred)})
print("\nB. no accelerometer features:", Xn.shape[1], "columns")
print(pd.DataFrame(res).round(3).to_string(index=False))

# C. figure: within-activity view of the per-subject-standardised PCA space
sel = [2, 3, 5, 17]
names = {2: "sitting", 3: "standing", 5: "running", 17: "ironing"}
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for a_, aid in zip(ax, sel):
    m = (meta["activity_id"] == aid).to_numpy()
    a_.scatter(Ts[m, 0], Ts[m, 1], s=6, c=y[m], cmap="coolwarm")
    a_.set_title(f"{names[aid]} (red = efficient)")
    a_.set(xlabel="PC1", ylabel="PC2")
fig.tight_layout()
fig.savefig("outputs/figures/within_activity_v2.png", dpi=150)
print("saved outputs/figures/within_activity_v2.png")