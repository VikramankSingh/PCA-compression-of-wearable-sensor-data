import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

X = pd.read_pickle("data/processed/features.pkl")
meta = pd.read_pickle("data/processed/meta_labeled_v2.pkl")
y = meta["efficient_v2"].to_numpy()

# 1. Loadings: which sensor / statistic drives each PC?
Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=3).fit(Z)
imus = ["hand", "chest", "ankle"]
stats = ["mean", "std", "min", "max", "energy", "iqr", "domfreq", "specent"]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.2))
for i in range(3):
    L = pd.Series(np.abs(pca.components_[i]), index=X.columns)
    M = np.array([[L[[c for c in X.columns
                      if c.startswith(im + "_") and c.endswith("_" + s)]].mean()
                   for s in stats] for im in imus])
    h = ax[i].imshow(M, cmap="viridis", aspect="auto")
    ax[i].set_xticks(range(8)); ax[i].set_xticklabels(stats, rotation=45, fontsize=8)
    ax[i].set_yticks(range(3)); ax[i].set_yticklabels(imus)
    ax[i].set_title(f"PC{i+1} |loading| ({pca.explained_variance_ratio_[i]*100:.1f}%)")
    fig.colorbar(h, ax=ax[i])
fig.tight_layout(); fig.savefig("outputs/figures/loadings_heatmap.png", dpi=150)
top = pd.Series(pca.components_[0], index=X.columns).abs().sort_values(ascending=False)
print("Top PC1 features:\n", top.head(8).round(3).to_string())

# 2. PCA fitted separately inside each activity (per-subject standardised)
aris = []
for a in sorted(meta["activity_id"].unique()):
    m = (meta["activity_id"] == a).to_numpy()
    Za = (X[m].groupby(meta.loc[m, "subject"].to_numpy())
          .transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).fillna(0).to_numpy())
    Ta = PCA(n_components=0.95).fit_transform(Za)
    km = KMeans(2, n_init=10, random_state=42).fit(Ta)
    aris.append(adjusted_rand_score(y[m], km.labels_))
print("\n2. per-activity PCA: mean ARI =", round(float(np.mean(aris)), 3), np.round(aris, 3))

# 3. How much of the label is just 'movement output'?
med = meta.groupby(["subject", "activity_id"])["output"].transform("median")
y_out = (meta["output"] > med).astype(int)
print("\n3. label agrees with output-only label:", round(float((y == y_out).mean()), 3))
print("   spearman(E, output):", round(spearmanr(meta["E"], meta["output"])[0], 3))
print("   spearman(E, 1/cost):", round(spearmanr(meta["E"], 1 / meta["cost"])[0], 3))