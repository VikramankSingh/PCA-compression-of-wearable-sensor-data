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
TEAL, ORANGE, GREY, BLUE, VIOLET = "#2dd4bf", "#ff7a59", "#94a3b8", "#38bdf8", "#8b5cf6"
ACT = {1: "Lying", 2: "Sitting", 3: "Standing", 4: "Walking", 5: "Running",
       6: "Cycling", 7: "Nordic walking", 12: "Ascending stairs",
       13: "Descending stairs", 16: "Vacuum cleaning", 17: "Ironing",
       24: "Rope jumping"}
LABELS = {
    "v1 · median per activity (all people)": "efficient",
    "v2 · median per person + activity (output ÷ HR cost)": "efficient_v2",
    "v3 · HR cost vs expected for the effort (intensity-free)": "efficient_v3",
}
ACT_ICON = {1: "🛏️", 2: "🪑", 3: "🧍", 4: "🚶", 5: "🏃", 6: "🚴", 7: "🥾",
            12: "🪜", 13: "⬇️", 16: "🧹", 17: "👔", 24: "🪢"}
ACT_LAB = {a: f"{ACT_ICON.get(a, '•')} {n}" for a, n in ACT.items()}
EFF = {0: "Inefficient", 1: "Efficient"}
EFF_SCALE = alt.Scale(domain=["Inefficient", "Efficient"], range=[ORANGE, TEAL])

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}
.stApp{background:
  radial-gradient(1100px 560px at 8% -8%, rgba(45,212,191,.17), transparent 60%),
  radial-gradient(900px 520px at 100% 0%, rgba(139,92,246,.18), transparent 55%),
  radial-gradient(800px 500px at 50% 120%, rgba(56,189,248,.10), transparent 60%), #0b1020;}
#MainMenu, footer {visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.2rem;max-width:1280px}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#10183a 0%,#0b1020 100%);
  border-right:1px solid rgba(255,255,255,.07)}
.brand{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .6rem}
.brand .logo{width:38px;height:38px;border-radius:12px;display:grid;place-items:center;font-size:1.3rem;
  background:linear-gradient(135deg,#2dd4bf,#8b5cf6);box-shadow:0 6px 18px rgba(45,212,191,.35)}
.brand b{font-size:1.2rem;letter-spacing:.2px}
.brand small{display:block;opacity:.6;font-size:.72rem;margin-top:-2px}
.hero{position:relative;overflow:hidden;border-radius:24px;padding:1.9rem 2rem 1.7rem;margin-bottom:1.1rem;
  background:linear-gradient(125deg,#16224f 0%,#1b3a6b 38%,#0f766e 100%);
  border:1px solid rgba(255,255,255,.14);box-shadow:0 18px 50px rgba(0,0,0,.45)}
.hero:before{content:"";position:absolute;inset:-40% -10% auto auto;width:520px;height:520px;border-radius:50%;
  background:radial-gradient(circle,rgba(139,92,246,.55),transparent 65%);filter:blur(10px);animation:float 9s ease-in-out infinite}
@keyframes float{0%,100%{transform:translate(0,0)}50%{transform:translate(-40px,30px)}}
.hero h1{position:relative;margin:.55rem 0 .2rem;font-size:3rem;font-weight:800;letter-spacing:-1px;color:#fff;line-height:1.05}
.hero h1 span{background:linear-gradient(90deg,#5eead4,#7dd3fc);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{position:relative;max-width:54%;margin:.4rem 0 0;font-size:1.05rem;line-height:1.5;color:rgba(255,255,255,.88)}
.chip{position:relative;display:inline-block;padding:.22rem .75rem;margin:0 .4rem .3rem 0;border-radius:999px;
  background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.2);font-size:.78rem;font-weight:600;color:#fff}
.ecg{position:absolute;right:1.6rem;top:50%;transform:translateY(-35%);width:38%;max-width:470px;opacity:.95}
.ecg path{fill:none;stroke:#5eead4;stroke-width:3;stroke-linecap:round;stroke-linejoin:round;
  filter:drop-shadow(0 0 6px rgba(94,234,212,.9));stroke-dasharray:900;stroke-dashoffset:900;animation:ecg 3.4s linear infinite}
@keyframes ecg{0%{stroke-dashoffset:900}60%{stroke-dashoffset:0}100%{stroke-dashoffset:-900}}
.sec{display:flex;align-items:center;gap:.65rem;font-size:1.3rem;font-weight:700;margin:1.4rem 0 .7rem}
.sec:before{content:"";width:6px;height:1.4rem;border-radius:4px;background:linear-gradient(#2dd4bf,#8b5cf6)}
.card{border-radius:18px;padding:1rem 1.15rem;background:rgba(255,255,255,.045);
  border:1px solid rgba(255,255,255,.09);box-shadow:0 8px 26px rgba(0,0,0,.28);height:100%}
.kpi{position:relative;overflow:hidden;border-radius:18px;padding:.95rem 1.1rem;
  background:linear-gradient(160deg,rgba(255,255,255,.075),rgba(255,255,255,.025));
  border:1px solid rgba(255,255,255,.10);box-shadow:0 8px 24px rgba(0,0,0,.3)}
.kpi:after{content:"";position:absolute;left:0;top:0;height:3px;width:100%;
  background:linear-gradient(90deg,var(--a,#2dd4bf),transparent)}
.kpi .ic{font-size:1.25rem;opacity:.95}
.kpi .v{font-size:1.85rem;font-weight:800;line-height:1.15;margin-top:.15rem;
  background:linear-gradient(90deg,#fff,var(--a,#5eead4));-webkit-background-clip:text;background-clip:text;color:transparent}
.kpi .l{font-size:.78rem;opacity:.72;margin-top:.1rem}
.note{border-left:4px solid #2dd4bf;padding:.65rem 1rem;border-radius:10px;background:rgba(45,212,191,.09);margin:.5rem 0 1rem;font-size:.93rem}
.note.warn{border-left-color:#ff7a59;background:rgba(255,122,89,.10)}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:.9rem}
.step{display:flex;gap:.8rem;align-items:flex-start}
.step .n{flex:none;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:800;color:#04121a;
  background:linear-gradient(135deg,#2dd4bf,#38bdf8)}
.step b{display:block;margin-bottom:.15rem}.step span{opacity:.8;font-size:.9rem}
.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:.9rem}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:.9rem}
.ins{display:flex;gap:.8rem}.ins .e{font-size:1.6rem}.ins b{display:block;margin-bottom:.2rem}
.ins span{opacity:.82;font-size:.92rem;line-height:1.45}
.vd{border-radius:18px;padding:1rem 1.1rem;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.045)}
.vd .t{font-weight:700;margin:.2rem 0}.vd .s{opacity:.8;font-size:.88rem;line-height:1.4}
.vd.good{border-color:rgba(45,212,191,.45);background:linear-gradient(160deg,rgba(45,212,191,.14),rgba(255,255,255,.02))}
.vd.warn{border-color:rgba(255,122,89,.5);background:linear-gradient(160deg,rgba(255,122,89,.15),rgba(255,255,255,.02))}
.sq{display:grid;grid-template-columns:1.7fr 1fr;gap:1.4rem;align-items:center}
.dots{display:flex;flex-wrap:wrap;gap:4px}
.dots i{width:11px;height:11px;border-radius:3px;background:rgba(255,255,255,.09)}
.dots i.on{background:linear-gradient(135deg,#2dd4bf,#38bdf8);box-shadow:0 0 8px rgba(45,212,191,.55)}
.sq .big{font-size:3.2rem;font-weight:800;line-height:1;
  background:linear-gradient(90deg,#5eead4,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent}
.sq .cap{opacity:.8;margin:.35rem 0 .7rem}
.legend{font-size:.82rem;opacity:.85}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 .35rem 0 .8rem;vertical-align:middle}
[data-testid="stTabs"] [role="tablist"]{gap:.35rem;background:rgba(255,255,255,.05);padding:.4rem;border-radius:16px;
  border:1px solid rgba(255,255,255,.08);flex-wrap:wrap}
[data-testid="stTab"]{height:auto;padding:.55rem 1.05rem;border-radius:11px;font-weight:600;
  background:transparent;transition:background .2s}
[data-testid="stTab"]:hover{background:rgba(255,255,255,.07)}
[data-testid="stTab"][aria-selected="true"]{background:linear-gradient(120deg,#2dd4bf,#38bdf8);
  box-shadow:0 4px 16px rgba(45,212,191,.35)}
[data-testid="stTab"][aria-selected="true"] p{color:#04121a !important;font-weight:700}
[data-testid="stTab"] .react-aria-SelectionIndicator,[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"]{display:none !important}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:0;font-weight:700;padding:.55rem 1.1rem;color:#04121a;
  background:linear-gradient(120deg,#2dd4bf,#38bdf8);box-shadow:0 6px 18px rgba(45,212,191,.3);transition:transform .15s}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);color:#04121a}
div[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid rgba(255,255,255,.08)}
div[data-testid="stVegaLiteChart"],div[data-testid="stArrowVegaLiteChart"]{border-radius:16px;padding:.4rem;
  background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06)}
@media (max-width:900px){.steps,.grid2,.grid4,.sq{grid-template-columns:1fr}.ecg{display:none}.hero h1{font-size:2.3rem}.hero p{max-width:100%}}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def html(s: str):
    """Render raw HTML (blank/indented lines would turn into markdown code blocks)."""
    st.markdown("\n".join(l.strip() for l in s.splitlines() if l.strip()), unsafe_allow_html=True)


def sec(text):
    html(f'<div class="sec">{text}</div>')


def kpi(col, value, label, icon="", accent="#2dd4bf"):
    col.markdown(f'<div class="kpi" style="--a:{accent}"><div class="ic">{icon}</div>'
                 f'<div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def note(text, warn=False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>',
                unsafe_allow_html=True)


def dots(total, keep):
    cells = "".join('<i class="on"></i>' if j < keep else "<i></i>" for j in range(total))
    return f'<div class="dots">{cells}</div>'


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
    html('<div class="hero"><span class="chip">setup needed</span><h1>Move<span>Map</span></h1>'
         '<p>The data files were not found yet. Run the pipeline first, from the project root:</p></div>')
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
    html('<div class="brand"><div class="logo">🏃</div><div><b>MoveMap</b>'
         '<small>PCA movement explorer</small></div></div>')
    st.markdown("##### ⚙️ Controls")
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
html("""
<div class="hero">
<span class="chip">PAMAP2 dataset</span><span class="chip">3 IMUs + heart rate</span><span class="chip">PCA compression</span>
<h1>Move<span>Map</span></h1>
<p>Squeeze hundreds of wearable-sensor features into a handful of principal components,
then explore what the compressed movement space does, and does not, reveal about efficiency.</p>
<svg class="ecg" viewBox="0 0 600 120" xmlns="http://www.w3.org/2000/svg"><path pathLength="900"
d="M0 62 L90 62 L108 62 L122 22 L138 102 L152 62 L230 62 L248 62 L262 32 L276 92 L290 62 L390 62 L408 62 L422 16 L438 106 L452 62 L600 62"/></svg>
</div>
""")

tabs = st.tabs(["🏠 Start", "🗜️ Compression", "🗺️ Movement map", "🧭 Drivers",
                "⚖️ Efficiency lab", "🔬 Inspector", "📋 Results"])

# ----------------------------------------------------------- 1. start here
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], f"{len(X):,}", "windows of 5.12 s", "🪟", TEAL)
    kpi(c[1], f"{meta['subject'].nunique()}", "people (subjects)", "👥", BLUE)
    kpi(c[2], f"{d} → {k}", "features → components", "🧬", VIOLET)
    kpi(c[3], f"{d / k:.1f}×", "compression ratio", "🗜️", TEAL)
    kpi(c[4], f"{rmse:.3f}", "reconstruction RMSE", "🎯", ORANGE)

    sec("Watch the compression happen")
    html(f"""
    <div class="card sq"><div>{dots(d, k)}</div>
    <div><div class="big">{d / k:.1f}×</div>
    <div class="cap">smaller. {d} features become <b>{k}</b> components while keeping
    <b>{cum[k - 1] * 100:.1f}%</b> of the information.</div>
    <div class="legend"><i style="background:linear-gradient(135deg,#2dd4bf,#38bdf8)"></i>kept
    <i style="background:rgba(255,255,255,.18)"></i>dropped</div>
    <div class="legend" style="margin-top:.5rem;opacity:.65">Each square is one feature. Move the
    <em>Variance to keep</em> slider in the sidebar and watch it change.</div></div></div>
    """)

    sec("How to use MoveMap")
    html("""
    <div class="steps">
    <div class="card step"><div class="n">1</div><div><b>Set the dials</b><span>Pick how much information to keep and which efficiency label to use (sidebar).</span></div></div>
    <div class="card step"><div class="n">2</div><div><b>Explore</b><span>Compression, Movement map and Drivers. Hover any dot for details.</span></div></div>
    <div class="card step"><div class="n">3</div><div><b>Test the claims</b><span>Efficiency lab and Results show how far the efficiency idea really holds.</span></div></div>
    </div>
    """)

    sec("The story in four cards")
    html(f"""
    <div class="grid2">
    <div class="card ins"><div class="e">🗜️</div><div><b>Compression works</b><span>{d} features shrink to {k} components ({d / k:.1f}× smaller), keeping {cum[k - 1] * 100:.1f}% of the variance.</span></div></div>
    <div class="card ins"><div class="e">🧭</div><div><b>PC1 is movement intensity</b><span>It carries {evr[0] * 100:.1f}% of the variance, mainly ankle and chest accelerometer spread.</span></div></div>
    <div class="card ins"><div class="e">✅</div><div><b>PCA keeps the signal</b><span>Classifiers on the components score within about 2 F1 points of the raw features on unseen people.</span></div></div>
    <div class="card ins"><div class="e">⚠️</div><div><b>Efficiency is the hard part</b><span>Once movement intensity is removed (label v3), no efficiency signal is recoverable from the sensors.</span></div></div>
    </div>
    """)
    st.write("")
    note("Efficiency here is a <b>proxy</b> (movement output relative to heart-rate cost), "
         "not a measured ground truth. Heart rate also lags effort.", warn=True)

# ------------------------------------------------------ 2. compression lab
with tabs[1]:
    sec("How many components do we need?")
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

    sec("Trade-off table")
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

    sec("Try any k")
    kt = st.slider("Number of components", 1, d, k, key="k_try")
    c = st.columns(4)
    kpi(c[0], f"{cum[kt - 1] * 100:.1f}%", "variance kept", "📊", TEAL)
    kpi(c[1], f"{d / kt:.1f}×", "compression ratio", "🗜️", BLUE)
    kpi(c[2], f"{(1 - kt / d) * 100:.0f}%", "storage saved", "💾", VIOLET)
    kpi(c[3], f"{rmse_for(kt):.3f}", "reconstruction RMSE", "🎯", ORANGE)
    st.write("")
    html(f'<div class="card">{dots(d, kt)}</div>')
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
    sec("Every dot is one 5.12 s window of movement")
    c1, c2, c3 = st.columns([1, 1, 2])
    pc_fmt = lambda i: f"PC{i} ({evr[i - 1] * 100:.1f}%)"
    xi = c1.selectbox("X axis", list(range(1, 11)), 0, format_func=pc_fmt)
    yi = c2.selectbox("Y axis", list(range(1, 11)), 1, format_func=pc_fmt)
    color_by = c3.radio("Colour by", ["Efficiency label", "Activity", "Person",
                                      "Movement output", "Heart-rate cost"], horizontal=True)
    f1, f2 = st.columns(2)
    present = [a for a in ACT if a in set(meta["activity_id"])]
    acts_sel = f1.multiselect("Activities", present, default=present,
                              format_func=lambda a: ACT_LAB.get(a, str(a)),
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
    sec("Which sensors and statistics build each component?")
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
    sec("Is the efficiency label measuring efficiency, or just effort?")
    omed = meta.groupby(["subject", "activity_id"])["output"].transform("median")
    out_lab = (meta["output"] > omed).astype(int)
    rows = []
    for nm, col in avail.items():
        rows.append({"label": nm,
                     "agrees with 'moves harder than usual'": f"{(meta[col] == out_lab).mean() * 100:.0f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    note("About <b>50%</b> agreement means the label is independent of movement intensity. "
         "Much higher means 'efficient' is mostly just 'moving more'.", warn=True)

    sec("One person, one activity")
    c1, c2 = st.columns(2)
    sub_pick = c1.selectbox("Person", sorted(meta["subject"].unique()), key="eff_sub")
    acts_for = sorted(meta.loc[meta["subject"] == sub_pick, "activity_id"].unique())
    act_pick = c2.selectbox("Activity", acts_for, format_func=lambda a: ACT_LAB.get(a, str(a)),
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
    sec("Look inside one window: what does compression keep?")
    c1, c2, c3 = st.columns([1, 1, 2])
    w_sub = c1.selectbox("Person", sorted(meta["subject"].unique()), key="w_sub")
    w_acts = sorted(meta.loc[meta["subject"] == w_sub, "activity_id"].unique())
    w_act = c2.selectbox("Activity", w_acts, format_func=lambda a: ACT_LAB.get(a, str(a)), key="w_act")
    idx_pool = np.where((meta["subject"] == w_sub) & (meta["activity_id"] == w_act))[0]
    pos = c3.slider("Window number", 1, len(idx_pool), 1, key="w_pos") if len(idx_pool) > 1 else 1
    i = int(idx_pool[pos - 1])
    rec = T[i, :k] @ V[:k] + mu
    err = float(np.sqrt(((Z[i] - rec) ** 2).mean()))
    c = st.columns(4)
    kpi(c[0], ACT_LAB.get(w_act, str(w_act)), f"person {w_sub}, window {pos}", "🔬", TEAL)
    kpi(c[1], f"{err:.3f}", f"this window's RMSE (average {rmse:.3f})", "🎯", ORANGE)
    kpi(c[2], f"{meta.loc[i, 'hr_mean']:.0f} bpm", "mean heart rate", "❤️", "#fb7185")
    kpi(c[3], EFF[int(y[i])], f"label ({label_name.split(' ·')[0]})", "🏷️", VIOLET)
    st.write("")
    a, b = st.columns(2)
    bg = pd.DataFrame({"x": T[:, 0], "y": T[:, 1]})
    here = pd.DataFrame({"x": [T[i, 0]], "y": [T[i, 1]]})
    mapch = (alt.Chart(bg).mark_circle(size=12, opacity=0.25, color=GREY).encode(x=alt.X("x:Q", title="PC1"), y=alt.Y("y:Q", title="PC2")) +
             alt.Chart(here).mark_point(size=260, color=ORANGE, filled=True).encode(x=alt.X("x:Q", title="PC1"), y=alt.Y("y:Q", title="PC2")))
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
    sec("Do compressed features perform as well as the raw ones?")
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
            y=alt.Y("f1:Q", title="F1", scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("features:N", scale=alt.Scale(domain=["raw", "PCA 95%"], range=[GREY, TEAL]), title=None),
            column=alt.Column("label:N", title="label version"),
            row=alt.Row("model:N", title=None),
            tooltip=["label", "model", "features", alt.Tooltip("f1:Q", format=".3f"),
                     alt.Tooltip("accuracy:Q", format=".3f")]).properties(height=120, width=210)
        st.altair_chart(bar, key="res_chart")
        st.caption("F1 with leave-one-subject-out validation, from your saved evaluation runs "
                   "(evaluate.py, diagnostics.py, experiments3.py).")
    else:
        st.info("No saved metric files found in outputs/. Run the evaluation scripts to fill this in.")

    sec("Try it yourself: hold one person out")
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

    sec("Verdict")
    html(f"""
    <div class="grid4">
    <div class="vd good"><div>✅</div><div class="t">Compression</div><div class="s">{d / k:.1f}× fewer features at {cum[k - 1] * 100:.0f}% variance; reconstruction error matches the information discarded.</div></div>
    <div class="vd good"><div>✅</div><div class="t">PCA keeps the signal</div><div class="s">Within about 2 F1 points of raw features, tested on people the model never saw.</div></div>
    <div class="vd warn"><div>⚠️</div><div class="t">Efficiency clusters</div><div class="s">Unsupervised clusters barely line up with the label (mean ARI about 0.08 for v2, about 0 for v3).</div></div>
    <div class="vd warn"><div>⚠️</div><div class="t">Why</div><div class="s">The dominant PCs encode movement intensity and activity type; the label is a noisy proxy.</div></div>
    </div>
    """)
    st.write("")
    note("Future work: a validated efficiency measure (e.g. oxygen uptake), heart-rate lag "
         "correction, nonlinear embeddings (UMAP / autoencoder) and more athletes.", warn=True)