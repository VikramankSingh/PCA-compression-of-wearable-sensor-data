import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Wearable Sensor PCA", layout="wide")
st.title("PCA Compression of Wearable Sensor Data")

uploaded = st.sidebar.file_uploader("Upload sensor CSV", type="csv")

@st.cache_data
def demo_data(n=500, channels=12):
    rng = np.random.default_rng(42)
    base = rng.normal(size=(n, 3))
    mix = rng.normal(size=(3, channels))
    X = base @ mix + rng.normal(scale=0.3, size=(n, channels))
    return pd.DataFrame(X, columns=[f"ch{i+1}" for i in range(channels)])

df = pd.read_csv(uploaded) if uploaded else demo_data()
if not uploaded:
    st.info("Showing demo data. Upload a CSV in the sidebar to use your own.")

num = df.select_dtypes("number")
st.write("Data preview", num.head())

n_comp = st.sidebar.slider("Components", 2, min(10, num.shape[1]), 2)
X = StandardScaler().fit_transform(num)
pca = PCA(n_components=n_comp).fit(X)
Z = pca.transform(X)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Explained variance")
    fig, ax = plt.subplots()
    ax.bar(range(1, n_comp + 1), pca.explained_variance_ratio_)
    ax.set_xlabel("Component"); ax.set_ylabel("Variance ratio")
    st.pyplot(fig)
    st.write(f"Total variance kept: **{pca.explained_variance_ratio_.sum():.1%}**")
with c2:
    st.subheader("PC1 vs PC2")
    fig, ax = plt.subplots()
    ax.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.6)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    st.pyplot(fig)