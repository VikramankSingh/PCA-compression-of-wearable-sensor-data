import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ACT = {1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running",
       6: "cycling", 7: "nordic walking", 12: "ascending stairs",
       13: "descending stairs", 16: "vacuum cleaning", 17: "ironing",
       24: "rope jumping"}

X = pd.read_pickle("data/processed/features.pkl")
meta = pd.read_pickle("data/processed/meta.pkl")

# ---------- efficiency label: movement output / cardiac cost ----------
std_cols = [c for c in X.columns if "acc16" in c and c.endswith("_std")]
out = X[std_cols].mean(axis=1)                       # dynamic acceleration
meta["output"] = (out - out.min()) / (out.max() - out.min())

g = meta.groupby("subject")["hr_mean"]
hr_rest = g.transform(lambda s: s.quantile(0.05))    # per-subject estimates
hr_max = g.transform("max")
meta["cost"] = ((meta["hr_mean"] - hr_rest) / (hr_max - hr_rest)).clip(lower=0.05)

meta["E"] = meta["output"] / meta["cost"]
med = meta.groupby("activity_id")["E"].transform("median")
meta["efficient"] = (meta["E"] > med).astype(int)    # median split within activity
meta.to_pickle("data/processed/meta_labeled.pkl")
print("efficient share:", meta["efficient"].mean().round(3))

# ---------- PCA ----------
Z = StandardScaler().fit_transform(X)
d = Z.shape[1]
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)

for target in (0.95, 0.99):
    k = int(np.argmax(cum >= target) + 1)
    p = PCA(n_components=k).fit(Z)
    rmse = np.sqrt(((Z - p.inverse_transform(p.transform(Z))) ** 2).mean())
    print(f"{int(target*100)}% variance: k={k}, compression={d/k:.1f}x, RMSE={rmse:.4f}")
print("PC1/PC2/PC3 variance:", pca.explained_variance_ratio_[:3].round(3))

T = pca.transform(Z)[:, :3]
np.save("data/processed/pcs3.npy", T)

# ---------- plots ----------
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(1, d + 1), cum)
ax.axhline(0.95, ls="--", c="r"); ax.axhline(0.99, ls="--", c="g")
ax.set(xlabel="components", ylabel="cumulative explained variance", title="Scree")
fig.tight_layout(); fig.savefig("outputs/figures/scree.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, name in ACT.items():
    m = meta["activity_id"] == a
    ax[0].scatter(T[m, 0], T[m, 1], s=6, label=name)
ax[0].legend(fontsize=6, markerscale=2); ax[0].set_title("PC1 vs PC2 by activity")
ax[1].scatter(T[:, 0], T[:, 1], s=6, c=meta["efficient"], cmap="coolwarm")
ax[1].set_title("PC1 vs PC2 by efficiency (red = efficient)")
for a_ in ax: a_.set(xlabel="PC1", ylabel="PC2")
fig.tight_layout(); fig.savefig("outputs/figures/pc_scatter.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(3, 4, figsize=(14, 9), sharex=True, sharey=True)
for a_, (aid, name) in zip(axes.ravel(), ACT.items()):
    m = meta["activity_id"] == aid
    a_.scatter(T[m, 0], T[m, 1], s=5, c=meta.loc[m, "efficient"], cmap="coolwarm")
    a_.set_title(name, fontsize=9)
fig.suptitle("PC1 vs PC2 within each activity (red = efficient)")
fig.tight_layout(); fig.savefig("outputs/figures/pc_by_activity.png", dpi=150); plt.close(fig)
print("figures saved to outputs/figures")