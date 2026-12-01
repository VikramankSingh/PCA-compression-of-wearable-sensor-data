"""MoveMap - interactive explorer for PCA-compressed wearable-sensor data (SIH26047).

Run from the project root:   streamlit run app.py
Needs the files produced by src/features.py, src/pca_compress.py,
src/diagnostics.py and src/experiments3.py (data/processed/*.pkl).
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="MoveMap | PCA movement-efficiency explorer",
                   page_icon="🏃", layout="wide")
alt.data_transformers.disable_max_rows()

ROOT = Path(__file__).resolve().parent
PROC, OUT = ROOT / "data" / "processed", ROOT / "outputs"
TEAL, ORANGE, GREY = "#2a9d8f", "#e76f51", "#9aa3b2"
ACT = {1: "Lying", 2: "Sitting", 3: "Standing", 4: "Walking", 5: "Running",
       6: "Cycling", 7: "Nordic walking", 12: "Ascending stairs",
       13: "Descending stairs", 16: "Vacuum cleaning", 17: "Ironing",
       24: "Rope jumping"}
LABELS = {
    "v1 · median per activity (all people)": "efficient",
    "v2 · median per person + activity (output ÷ HR cost)": "efficient_v2",
    "v3 · HR cost vs expected for the effort (intensity-free)": "efficient_v3",
}
EFF = {0: "Inefficient", 1: "Efficient"}
EFF_SCALE = alt.Scale(domain=["Inefficient", "Efficient"], range=[ORANGE, TEAL])

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{padding:1.3rem 1.6rem;border-radius:18px;margin-bottom:1rem;color:#fff;
      background:linear-gradient(120deg,#1E2761 0%,#2a9d8f 100%)}
.hero h1{margin:0;font-size:2.1rem;color:#fff}
.hero p{margin:.35rem 0 0;opacity:.93;font-size:1.02rem}
.kpi{border:1px solid rgba(128,128,128,.28);border-radius:14px;
     padding:.8rem 1rem;background:rgba(128,128,128,.07)}
.kpi .v{font-size:1.65rem;font-weight:700;line-height:1.15}
.kpi .l{font-size:.8rem;opacity:.75}
.note{border-left:4px solid #2a9d8f;padding:.55rem .9rem;border-radius:6px;
      background:rgba(42,157,143,.10);margin:.4rem 0 .9rem}
.note.warn{border-left-color:#e76f51;background:rgba(231,111,81,.10)}
.step{border:1px dashed rgba(128,128,128,.45);border-radius:12px;padding:.7rem .9rem;height:100%}
</style>
""", unsafe_allow_html=True)


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div>'
                 f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


def note(text, warn=False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading windows…")
def load_data():
    X = pd.read_pickle(PROC / "features.pkl")
    for name in ("meta_labeled_v3.pkl", "meta_labeled_v2.pkl", "meta_labeled.pkl"):
        if (PROC / name).exists():
            return X, pd.read_pickle(PROC / name), name
    return X, None, None


try:
    X, meta, meta_file = load_data()
except FileNotFoundError:
    X, meta, meta_file = None, None, None

if X is None or meta is None:
    st.markdown('<div class="hero"><h1>🏃 MoveMap</h1>'
                '<p>Data files not found yet.</p></div>', unsafe_allow_html=True)
    st.error("Run the pipeline first, from the project root:")
    st.code("python src/data_loader.py\npython src/features.py\n"
            "python src/pca_compress.py\npython src/diagnostics.py\n"
            "python src/experiments3.py", language="powershell")
    st.stop()

meta = meta.reset_index(drop=True)
avail = {n: c for n, c in LABELS.items() if c in meta.columns}
if not avail:
    st.error("No efficiency label found. Run `python src/pca_compress.py` first.")
    st.stop()
d_total = X.shape[1]
COLS = pd.DataFrame([c.split("_") for c in X.columns],
                    columns=["imu", "sensor", "axis", "stat"], index=X.columns)


@st.cache_data(show_spinner="Fitting PCA…")
def fit_pca(per_subject: bool):
    if per_subject:
        g = X.groupby(meta["subject"].to_numpy())
        Z = ((X - g.transform("mean")) / (g.transform("std") + 1e-9)).fillna(0).to_numpy()
    else:
        Z = StandardScaler().fit_transform(X)
    p = PCA().fit(Z)
    return Z, p.transform(Z), p.components_, p.explained_variance_ratio_, p.mean_


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    target = st.slider("Variance to keep", 0.80, 0.99, 0.95, 0.01, format="%.2f",
                       help="How much of the original information the compressed "
                            "version must keep. Higher = more components.")
    per_subject = st.toggle("Remove person-to-person offsets", value=False,
                            help="Standardise every feature within each person, so "
                                 "differences between people don't dominate the map.")
    label_name = st.selectbox("Efficiency label", list(avail), index=min(1, len(avail) - 1),
                              help="How 'efficient' vs 'inefficient' windows are defined.")
    st.caption("v1/v2 mostly measure movement intensity. v3 removes it, "
               "so it is the strictest test of 'efficiency'.")
    st.divider()
    st.caption("Data: PAMAP2 (Reiss & Stricker, 2012), CC BY 4.0.\n\n"
               "Project SIH26047 · built with AI assistance (Claude).")

Z, T, V, evr, mu = fit_pca(per_subject)
cum = np.cumsum(evr)
d = Z.shape[1]


def k_for(t):
    return int(min(np.searchsorted(cum, t - 1e-12) + 1, d))


def rmse_for(k_):
    rec = T[:, :k_] @ V[:k_] + mu
    return float(np.sqrt(((Z - rec) ** 2).mean()))


k = k_for(target)
rmse = rmse_for(k)
lab_col = avail[label_name]
y = meta[lab_col].to_numpy()
lab_text = pd.Series(y).map(EFF).to_numpy()
act_text = meta["activity_id"].map(ACT).fillna(meta["activity_id"].astype(str)).to_numpy()
outp = meta["output"].to_numpy()
cost = meta["cost"].to_numpy()

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero"><h1>🏃 MoveMap</h1>
<p>Squeeze 288 wearable-sensor features into a few principal components, then explore
what the compressed movement space does (and does not) tell us about efficiency.</p></div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Start here", "🗜️ Compression lab", "🗺️ Movement map",
                "🧭 What drives the PCs", "⚖️ Efficiency label lab",
                "🔬 Window inspector", "📋 Results & verdict"])

# ----------------------------------------------------------- 1. start here
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], f"{len(X):,}", "windows of 5.12 s")
    kpi(c[1], f"{meta['subject'].nunique()}", "people (subjects)")
    kpi(c[2], f"{d} → {k}", "features → components")
    kpi(c[3], f"{d / k:.1f}×", "compression ratio")
    kpi(c[4], f"{rmse:.3f}", "reconstruction RMSE")
    st.write("")
    s = st.columns(3)
    s[0].markdown('<div class="step"><b>① Set the dial</b><br>Use the sidebar to choose how '
                  'much information to keep and which efficiency label to use.</div>',
                  unsafe_allow_html=True)
    s[1].markdown('<div class="step"><b>② Explore</b><br>Compression lab → Movement map → '
                  'What drives the PCs. Hover any point for details.</div>',
                  unsafe_allow_html=True)
    s[2].markdown('<div class="step"><b>③ Check the claims</b><br>Efficiency label lab and '
                  'Results show how far the efficiency idea really holds.</div>',
                  unsafe_allow_html=True)
    st.write("")
    st.markdown("#### The story in four lines")
    st.markdown(
        f"- **Compression works.** {d} features shrink to **{k}** components "
        f"({d / k:.1f}× smaller) while keeping {cum[k - 1] * 100:.1f}% of the variance.\n"
        f"- **PC1 is overall movement intensity** ({evr[0] * 100:.1f}% of the variance), "
        "mainly ankle and chest accelerometer spread.\n"
        "- **PCA keeps what raw features keep:** classifiers on the components score "
        "within about 2 F1 points of raw features (see *Results*).\n"
        "- **Efficiency is the hard part:** once movement intensity is removed (label v3) "
        "no efficiency signal is recoverable from the sensors.")
    note("Efficiency here is a <b>proxy</b> (movement output relative to heart-rate cost), "
         "not a measured ground truth. Heart rate also lags effort.", warn=True)

# ------------------------------------------------------ 2. compression lab
with tabs[1]:
    st.markdown("#### How many components do we need?")
    a, b = st.columns(2)
    cdf = pd.DataFrame({"components": np.arange(1, d + 1), "cumulative": cum})
    line = alt.Chart(cdf).mark_line(color=TEAL, strokeWidth=3).encode(
        x=alt.X("components:Q", title="number of components"),
        y=alt.Y("cumulative:Q", title="cumulative variance kept", scale=alt.Scale(domain=[0, 1])),
        tooltip=["components", alt.Tooltip("cumulative:Q", format=".3f")])
    ry = alt.Chart(pd.DataFrame({"y": [target]})).mark_rule(
        color=ORANGE, strokeDash=[5, 4]).encode(y="y:Q")
    rx = alt.Chart(pd.DataFrame({"x": [k]})).mark_rule(
        color=GREY, strokeDash=[5, 4]).encode(x="x:Q")
    a.altair_chart((line + ry + rx).properties(height=300), key="cum_chart")
    a.caption(f"Orange line = your target ({target:.0%}). Grey line = k = {k}.")
    sdf = pd.DataFrame({"PC": np.arange(1, 21), "variance": evr[:20] * 100})
    scree = alt.Chart(sdf).mark_bar(color=TEAL).encode(
        x=alt.X("PC:O", title="principal component"),
        y=alt.Y("variance:Q", title="% of total variance"),
        tooltip=["PC", alt.Tooltip("variance:Q", format=".2f")])
    b.altair_chart(scree.properties(height=300), key="scree_chart")
    b.caption("The first component alone carries a large share; the rest taper off.")

    st.markdown("#### Trade-off table")
    rows = []
    for t in (0.80, 0.90, 0.95, 0.99):
        kk = k_for(t)
        rows.append({"variance kept": f"{t:.0%}", "components k": kk,
                     "compression": f"{d / kk:.1f}×",
                     "storage saved": f"{(1 - kk / d) * 100:.0f}%",
                     "reconstruction RMSE": round(rmse_for(kk), 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    note("RMSE is in standardised units and is close to √(1 − variance kept): "
         "the error equals the information we chose to throw away.")

    st.markdown("#### Try any k")
    kt = st.slider("Number of components", 1, d, k, key="k_try")
    c = st.columns(4)
    kpi(c[0], f"{cum[kt - 1] * 100:.1f}%", "variance kept")
    kpi(c[1], f"{d / kt:.1f}×", "compression ratio")
    kpi(c[2], f"{(1 - kt / d) * 100:.0f}%", "storage saved")
    kpi(c[3], f"{rmse_for(kt):.3f}", "reconstruction RMSE")
    st.write("")
    out_df = pd.DataFrame(T[:, :k], columns=[f"PC{i + 1}" for i in range(k)])
    out_df.insert(0, "efficiency_label", lab_text)
    out_df.insert(0, "activity", act_text)
    out_df.insert(0, "subject", meta["subject"].to_numpy())
    st.download_button(f"⬇️ Download the compressed dataset ({k} components, CSV)",
                       out_df.to_csv(index=False).encode(), "compressed_windows.csv",
                       "text/csv")

# ------------------------------------------------------ 3. movement map
with tabs[2]:
    st.markdown("#### Every dot is one 5.12 s window of movement")
    c1, c2, c3 = st.columns([1, 1, 2])
    pc_fmt = lambda i: f"PC{i} ({evr[i - 1] * 100:.1f}%)"
    xi = c1.selectbox("X axis", list(range(1, 11)), 0, format_func=pc_fmt)
    yi = c2.selectbox("Y axis", list(range(1, 11)), 1, format_func=pc_fmt)
    color_by = c3.radio("Colour by", ["Efficiency label", "Activity", "Person",
                                      "Movement output", "Heart-rate cost"], horizontal=True)
    f1, f2 = st.columns(2)
    present = [a for a in ACT if a in set(meta["activity_id"])]
    acts_sel = f1.multiselect("Activities", present, default=present,
                              format_func=lambda a: ACT[a],
                              help="Pick one activity to compare efficiency inside it.")
    subs = sorted(meta["subject"].unique())
    subs_sel = f2.multiselect("People", subs, default=subs)
    mask = meta["activity_id"].isin(acts_sel).to_numpy() & meta["subject"].isin(subs_sel).to_numpy()
    if not mask.any():
        st.info("Nothing selected, pick at least one activity and one person.")
    else:
        df = pd.DataFrame({"x": T[mask, xi - 1], "y": T[mask, yi - 1],
                           "Efficiency": lab_text[mask], "Activity": act_text[mask],
                           "Person": meta.loc[mask, "subject"].astype(str).to_numpy(),
                           "Output": outp[mask], "HR_cost": cost[mask]})
        enc = {"Efficiency label": alt.Color("Efficiency:N", scale=EFF_SCALE),
               "Activity": alt.Color("Activity:N", scale=alt.Scale(scheme="tableau20")),
               "Person": alt.Color("Person:N", scale=alt.Scale(scheme="tableau10")),
               "Movement output": alt.Color("Output:Q", scale=alt.Scale(scheme="viridis"),
                                            title="movement output"),
               "Heart-rate cost": alt.Color("HR_cost:Q", scale=alt.Scale(scheme="inferno"),
                                            title="heart-rate cost")}[color_by]
        ch = alt.Chart(df).mark_circle(size=34, opacity=0.65).encode(
            x=alt.X("x:Q", title=pc_fmt(xi)), y=alt.Y("y:Q", title=pc_fmt(yi)),
            color=enc,
            tooltip=["Activity", "Person", "Efficiency", alt.Tooltip("Output:Q", format=".2f"),
                     alt.Tooltip("HR_cost:Q", format=".2f")]).properties(height=520).interactive()
        st.altair_chart(ch, key="map_chart")
        st.caption(f"{mask.sum():,} windows shown · scroll to zoom, drag to pan, "
                   "double-click to reset.")
        note("Colour by <b>Activity</b> first: the map is organised by what people are doing. "
             "Then pick a single activity and colour by <b>Efficiency label</b> to see whether "
             "efficient windows form their own cluster.")

# ----------------------------------------------- 4. what drives the PCs
with tabs[3]:
    st.markdown("#### Which sensors and statistics build each component?")
    pc = st.radio("Component", list(range(1, 7)), horizontal=True,
                  format_func=lambda i: f"PC{i} · {evr[i - 1] * 100:.1f}%")
    load = pd.Series(np.abs(V[pc - 1]), index=X.columns)
    hm = COLS.assign(loading=load).groupby(["imu", "stat"], as_index=False)["loading"].mean()
    stat_order = ["mean", "std", "min", "max", "energy", "iqr", "domfreq", "specent"]
    heat = alt.Chart(hm).mark_rect().encode(
        x=alt.X("stat:O", sort=stat_order, title="statistic"),
        y=alt.Y("imu:O", sort=["hand", "chest", "ankle"], title="sensor position"),
        color=alt.Color("loading:Q", scale=alt.Scale(scheme="viridis"), title="|loading|"),
        tooltip=["imu", "stat", alt.Tooltip("loading:Q", format=".4f")]).properties(height=220)
    a, b = st.columns([3, 2])
    a.altair_chart(heat, key="heat_chart")
    bs = COLS.assign(loading=load).groupby("sensor", as_index=False)["loading"].mean()
    bar = alt.Chart(bs).mark_bar(color=TEAL).encode(
        x=alt.X("sensor:N", title="sensor type"), y=alt.Y("loading:Q", title="mean |loading|"),
        tooltip=["sensor", alt.Tooltip("loading:Q", format=".4f")]).properties(height=220)
    b.altair_chart(bar, key="sensor_chart")
    top = pd.DataFrame({"feature": X.columns, "loading": V[pc - 1]})
    top["abs"] = top["loading"].abs()
    st.markdown("**Top 10 features**")
    st.dataframe(top.sort_values("abs", ascending=False).head(10)[["feature", "loading"]]
                 .round(4), hide_index=True)
    note("Bright cells = the sensor/statistic combinations that move this component most. "
         "PC1 is dominated by accelerometer spread (std, energy) on the ankle and chest, "
         "which is overall movement intensity.")

# --------------------------------------------- 5. efficiency label lab
with tabs[4]:
    st.markdown("#### Is the efficiency label measuring efficiency, or just effort?")
    omed = meta.groupby(["subject", "activity_id"])["output"].transform("median")
    out_lab = (meta["output"] > omed).astype(int)
    rows = []
    for nm, col in avail.items():
        rows.append({"label": nm,
                     "agrees with 'moves harder than usual'": f"{(meta[col] == out_lab).mean() * 100:.0f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    note("About <b>50%</b> agreement means the label is independent of movement intensity. "
         "Much higher means 'efficient' is mostly just 'moving more'.", warn=True)

    st.markdown("#### One person, one activity")
    c1, c2 = st.columns(2)
    sub_pick = c1.selectbox("Person", sorted(meta["subject"].unique()), key="eff_sub")
    acts_for = sorted(meta.loc[meta["subject"] == sub_pick, "activity_id"].unique())
    act_pick = c2.selectbox("Activity", acts_for, format_func=lambda a: ACT.get(a, str(a)),
                            key="eff_act")
    m = ((meta["subject"] == sub_pick) & (meta["activity_id"] == act_pick)).to_numpy()
    g = pd.DataFrame({"Output": outp[m], "HR_cost": cost[m], "Efficiency": lab_text[m]})
    pts = alt.Chart(g).mark_circle(size=60, opacity=0.75).encode(
        x=alt.X("Output:Q", title="movement output (0–1)"),
        y=alt.Y("HR_cost:Q", title="heart-rate cost (share of reserve)"),
        color=alt.Color("Efficiency:N", scale=EFF_SCALE),
        tooltip=[alt.Tooltip("Output:Q", format=".2f"), alt.Tooltip("HR_cost:Q", format=".2f"),
                 "Efficiency"])
    layers = pts
    if len(g) >= 3 and g["Output"].std() > 1e-9:
        slope, icpt = np.polyfit(g["Output"], g["HR_cost"], 1)
        xs = np.linspace(g["Output"].min(), g["Output"].max(), 20)
        layers = pts + alt.Chart(pd.DataFrame({"Output": xs, "HR_cost": slope * xs + icpt})
                                 ).mark_line(color=GREY, strokeDash=[6, 4]).encode(x="Output:Q", y="HR_cost:Q")
    st.altair_chart(layers.properties(height=400).interactive(), key="eff_chart")
    st.caption(f"{int(m.sum())} windows · dashed line = the heart-rate cost expected for each "
               "output level. Windows below the line cost less than expected (v3 'efficient').")

# --------------------------------------------------- 6. window inspector
with tabs[5]:
    st.markdown("#### Look inside one window: what does compression keep?")
    c1, c2, c3 = st.columns([1, 1, 2])
    w_sub = c1.selectbox("Person", sorted(meta["subject"].unique()), key="w_sub")
    w_acts = sorted(meta.loc[meta["subject"] == w_sub, "activity_id"].unique())
    w_act = c2.selectbox("Activity", w_acts, format_func=lambda a: ACT.get(a, str(a)), key="w_act")
    idx_pool = np.where((meta["subject"] == w_sub) & (meta["activity_id"] == w_act))[0]
    pos = c3.slider("Window number", 1, len(idx_pool), 1, key="w_pos") if len(idx_pool) > 1 else 1
    i = int(idx_pool[pos - 1])
    rec = T[i, :k] @ V[:k] + mu
    err = float(np.sqrt(((Z[i] - rec) ** 2).mean()))
    c = st.columns(4)
    kpi(c[0], ACT.get(w_act, str(w_act)), f"person {w_sub}, window {pos}")
    kpi(c[1], f"{err:.3f}", f"this window's RMSE (average {rmse:.3f})")
    kpi(c[2], f"{meta.loc[i, 'hr_mean']:.0f} bpm", "mean heart rate")
    kpi(c[3], EFF[int(y[i])], f"label ({label_name.split(' ·')[0]})")
    st.write("")
    a, b = st.columns(2)
    bg = pd.DataFrame({"x": T[:, 0], "y": T[:, 1]})
    here = pd.DataFrame({"x": [T[i, 0]], "y": [T[i, 1]]})
    mapch = (alt.Chart(bg).mark_circle(size=12, opacity=0.25, color=GREY).encode(x="x:Q", y="y:Q") +
             alt.Chart(here).mark_point(size=260, color=ORANGE, filled=True).encode(x="x:Q", y="y:Q"))
    a.altair_chart(mapch.properties(height=330, title="Where this window sits (PC1 vs PC2)"),
                   key="win_map")
    top_f = np.argsort(-np.abs(Z[i]))[:12]
    comp = pd.DataFrame({"feature": np.repeat(X.columns[top_f], 2),
                         "version": ["original", f"rebuilt from {k} PCs"] * 12,
                         "z": np.column_stack([Z[i, top_f], rec[top_f]]).ravel()})
    bars = alt.Chart(comp).mark_bar().encode(
        y=alt.Y("feature:N", title=None, sort=None), x=alt.X("z:Q", title="standardised value"),
        yOffset="version:N",
        color=alt.Color("version:N", scale=alt.Scale(range=[TEAL, GREY]), title=None),
        tooltip=["feature", "version", alt.Tooltip("z:Q", format=".2f")]
    ).properties(height=330, title="12 most unusual features: original vs rebuilt")
    b.altair_chart(bars, key="win_bars")
    note("Small gaps between the two bars = the compressed version still describes this window well. "
         "Lower k widens the gaps.")

# ------------------------------------------------- 7. results & verdict
with tabs[6]:
    st.markdown("#### Do compressed features perform as well as the raw ones?")
    frames = []
    for fname, version in (("classifier_metrics.csv", "v1"), ("classifier_metrics_v2.csv", "v2"),
                           ("classifier_metrics_v3.csv", "v3")):
        p = OUT / fname
        if p.exists():
            r = pd.read_csv(p)
            if "set" in r.columns:
                r = r[r["set"] == "all features"]
            r["label"] = version
            r["features"] = np.where(r["features"].str.startswith("raw"), "raw", "PCA 95%")
            frames.append(r[["label", "model", "features", "accuracy", "f1"]])
    if frames:
        res = pd.concat(frames, ignore_index=True)
        bar = alt.Chart(res).mark_bar().encode(
            x=alt.X("features:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("f1:Q", title="F1 (leave-one-subject-out)", scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("features:N", scale=alt.Scale(range=[GREY, TEAL]), title=None),
            column=alt.Column("label:N", title="label version"),
            row=alt.Row("model:N", title=None),
            tooltip=["label", "model", "features", alt.Tooltip("f1:Q", format=".3f"),
                     alt.Tooltip("accuracy:Q", format=".3f")]).properties(height=110, width=130)
        st.altair_chart(bar, key="res_chart")
        st.caption("From saved evaluation runs (src/evaluate.py, diagnostics.py, experiments3.py).")
    else:
        st.info("No saved metric files found in outputs/. Run the evaluation scripts to fill this in.")

    st.markdown("#### Try it yourself: hold one person out")
    c1, c2 = st.columns([1, 2])
    test_sub = c1.selectbox("Person to test on", sorted(meta["subject"].unique()), key="ho_sub")
    c2.caption(f"Trains logistic regression on everyone else with the **{label_name.split(' ·')[0]}** "
               f"label, once on all {d_total} raw features and once on {k} principal components "
               "(scaler and PCA fitted on the training people only, so there is no leakage).")
    if st.button("▶ Run held-out test", key="run_ho"):
        g_ = meta["subject"].to_numpy()
        tr, te = g_ != test_sub, g_ == test_sub
        out_rows = []
        with st.spinner("Training…"):
            for nm, steps in {f"Raw ({d_total})": [StandardScaler()],
                              f"PCA ({k})": [StandardScaler(), PCA(n_components=k)]}.items():
                pipe = make_pipeline(*steps, LogisticRegression(max_iter=2000))
                pipe.fit(X[tr], y[tr])
                pr = pipe.predict(X[te])
                out_rows.append({"features": nm, "accuracy": round(accuracy_score(y[te], pr), 3),
                                 "F1": round(f1_score(y[te], pr, zero_division=0), 3)})
        st.dataframe(pd.DataFrame(out_rows), hide_index=True)
        st.caption("One person is a small, noisy test: use it as an illustration, "
                   "not as a result. Chance is about 50%.")

    st.markdown("#### Verdict")
    st.markdown(
        "- ✅ **Compression:** about 3.5× fewer features at 95% variance, with error matching the "
        "discarded variance.\n"
        "- ✅ **PCA keeps the signal:** within about 2 F1 points of raw features on unseen people.\n"
        "- ⚠️ **Efficiency clusters:** unsupervised clusters barely line up with the efficiency "
        "label (mean ARI about 0.08 for v2, about 0 for v3).\n"
        "- ⚠️ **Why:** the dominant PCA directions encode movement intensity and activity type; "
        "heart-rate cost adds little that the IMUs can see, and the label is a noisy proxy.")
    note("Future work: a validated efficiency measure (e.g. oxygen uptake), heart-rate lag "
         "correction, nonlinear embeddings (UMAP / autoencoder) and more athletes.", warn=True)