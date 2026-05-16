import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Income Predictor · ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

  :root {
    --bg:        #0b0f19;
    --card:      #111827;
    --card2:     #1a2236;
    --accent:    #f5a623;
    --accent2:   #e8663d;
    --teal:      #2ec4b6;
    --text:      #e8edf5;
    --muted:     #8492a6;
    --border:    rgba(255,255,255,0.07);
    --glow:      rgba(245,166,35,0.15);
  }

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1321 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] .block-container { padding-top: 2rem; }

  /* Main area */
  .main .block-container {
    max-width: 1400px;
    padding: 2rem 2.5rem;
    background: var(--bg);
  }

  /* Hero header */
  .hero {
    background: linear-gradient(135deg, #111827 0%, #1a2236 60%, #0f1a2e 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(245,166,35,0.12) 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero::after {
    content: '';
    position: absolute;
    bottom: -80px; left: 40%;
    width: 340px; height: 200px;
    background: radial-gradient(ellipse, rgba(46,196,182,0.08) 0%, transparent 70%);
  }
  .hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    line-height: 1.1;
    background: linear-gradient(135deg, #f5a623, #e8663d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
  }
  .hero-sub {
    color: var(--muted);
    font-size: 1rem;
    font-weight: 300;
    letter-spacing: 0.02em;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(46,196,182,0.12);
    border: 1px solid rgba(46,196,182,0.3);
    color: var(--teal);
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    margin-top: 1rem;
    letter-spacing: 0.08em;
  }

  /* Metric cards */
  .metric-row { display: flex; gap: 1.2rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
  .metric-card {
    flex: 1; min-width: 180px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s, border-color 0.2s;
  }
  .metric-card:hover { transform: translateY(-3px); border-color: rgba(245,166,35,0.3); }
  .metric-card .accent-line {
    position: absolute; top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
  }
  .metric-label {
    font-size: 0.72rem; font-weight: 500;
    letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 0.6rem;
  }
  .metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem; line-height: 1;
    color: var(--text);
  }
  .metric-value.teal { color: var(--teal); }
  .metric-desc { font-size: 0.75rem; color: var(--muted); margin-top: 0.4rem; }

  /* Section titles */
  .section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.45rem;
    color: var(--text);
    margin: 0 0 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }
  .section-title span.dot {
    width: 8px; height: 8px;
    background: var(--accent);
    border-radius: 50%;
    display: inline-block;
  }

  /* Prediction result */
  .prediction-box {
    background: linear-gradient(135deg, #1a2236, #0f1a2e);
    border: 1px solid rgba(245,166,35,0.4);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    box-shadow: 0 0 60px rgba(245,166,35,0.08);
  }
  .pred-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem; letter-spacing: 0.15em;
    text-transform: uppercase; color: var(--muted);
    margin-bottom: 0.6rem;
  }
  .pred-value {
    font-family: 'DM Serif Display', serif;
    font-size: 3.5rem;
    background: linear-gradient(135deg, #f5a623, #e8663d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1;
  }
  .pred-unit { font-size: 1.4rem; opacity: 0.7; }

  /* Input labels */
  .stSlider label, .stSelectbox label, .stNumberInput label {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
  }

  /* Plotly chart background fix */
  .js-plotly-plot .plotly { background: transparent !important; }

  /* Sidebar labels */
  .sidebar-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--accent);
    padding: 1rem 0 0.5rem;
    border-top: 1px solid var(--border);
    margin-top: 0.5rem;
  }

  /* Custom divider */
  .divider {
    height: 1px;
    background: var(--border);
    margin: 2rem 0;
  }

  hr { border-color: var(--border) !important; }

  /* Streamlit overrides */
  .stButton > button {
    background: linear-gradient(135deg, #f5a623, #e8663d) !important;
    border: none !important;
    color: #0b0f19 !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.04em !important;
    padding: 0.65rem 2rem !important;
    border-radius: 10px !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--accent) !important;
  }

  [data-testid="stMetric"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
  }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {
    background: var(--card) !important;
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
    padding: 4px !important;
    gap: 4px !important;
  }
  .stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(245,166,35,0.2), rgba(232,102,61,0.2)) !important;
    color: var(--accent) !important;
  }
  .stTabs [data-baseweb="tab-panel"] {
    padding-top: 1.5rem !important;
  }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("Linear_reg.pkl")

model = load_model()
coef = model.coef_
feature_names = list(model.feature_names_in_)
intercept = model.intercept_

# Feature metadata for UI
FEATURE_META = {
    "Age":                         {"type": "slider", "min": 18, "max": 80, "default": 35, "step": 1},
    "Education_Level":             {"type": "select", "options": [0, 1, 2, 3, 4], "labels": ["No Formal", "High School", "Associate", "Bachelor's", "Master's+"], "default": 2},
    "Occupation":                  {"type": "select", "options": [0, 1, 2, 3, 4], "labels": ["Unemployed", "Blue-collar", "Service", "White-collar", "Professional"], "default": 2},
    "Number_of_Dependents":        {"type": "slider", "min": 0, "max": 10, "default": 2, "step": 1},
    "Location":                    {"type": "select", "options": [0, 1, 2], "labels": ["Rural", "Suburban", "Urban"], "default": 1},
    "Work_Experience":             {"type": "slider", "min": 0, "max": 45, "default": 10, "step": 1},
    "Marital_Status":              {"type": "select", "options": [0, 1, 2], "labels": ["Single", "Married", "Divorced"], "default": 1},
    "Employment_Status":           {"type": "select", "options": [0, 1, 2], "labels": ["Part-time", "Full-time", "Self-employed"], "default": 1},
    "Household_Size":              {"type": "slider", "min": 1, "max": 12, "default": 3, "step": 1},
    "Homeownership_Status":        {"type": "select", "options": [0, 1], "labels": ["Renting", "Owns Home"], "default": 0},
    "Type_of_Housing":             {"type": "select", "options": [0, 1, 2], "labels": ["Apartment", "House", "Condo"], "default": 0},
    "Gender":                      {"type": "select", "options": [0, 1], "labels": ["Female", "Male"], "default": 0},
    "Primary_Mode_of_Transportation": {"type": "select", "options": [0, 1, 2, 3], "labels": ["Public Transit", "Car", "Bike", "Walk"], "default": 1},
    "Income_log":                  {"type": "slider", "min": 8.0, "max": 14.0, "default": 10.5, "step": 0.1},
}

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">Income Prediction<br><i>Intelligence</i></div>
  <div class="hero-sub">Linear Regression · 14-feature demographic model · Real-time inference</div>
  <div class="hero-badge">sklearn · LinearRegression · v1.6.1</div>
</div>
""", unsafe_allow_html=True)

# ── Model metrics row ─────────────────────────────────────────────────────────
n_pos = int(np.sum(coef > 0))
n_neg = int(np.sum(coef < 0))
max_feat = feature_names[int(np.argmax(np.abs(coef)))]

st.markdown(f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="accent-line"></div>
    <div class="metric-label">Total Features</div>
    <div class="metric-value">{len(feature_names)}</div>
    <div class="metric-desc">Demographic & socioeconomic</div>
  </div>
  <div class="metric-card">
    <div class="accent-line"></div>
    <div class="metric-label">Positive Effect</div>
    <div class="metric-value teal">{n_pos}</div>
    <div class="metric-desc">Features boosting prediction</div>
  </div>
  <div class="metric-card">
    <div class="accent-line"></div>
    <div class="metric-label">Negative Effect</div>
    <div class="metric-value" style="color:#e8663d">{n_neg}</div>
    <div class="metric-desc">Features reducing prediction</div>
  </div>
  <div class="metric-card">
    <div class="accent-line"></div>
    <div class="metric-label">Dominant Feature</div>
    <div class="metric-value" style="font-size:1.2rem;padding-top:0.4rem">{max_feat.replace("_"," ")}</div>
    <div class="metric-desc">Highest absolute coefficient</div>
  </div>
  <div class="metric-card">
    <div class="accent-line"></div>
    <div class="metric-label">Intercept</div>
    <div class="metric-value" style="font-size:1.1rem;padding-top:0.3rem">{intercept:,.0f}</div>
    <div class="metric-desc">Model baseline (β₀)</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1.1, 1.9], gap="large")

# ── Sidebar inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;color:#f5a623;margin-bottom:0.2rem;">
      Configure Profile
    </div>
    <div style="font-size:0.78rem;color:#8492a6;margin-bottom:1.5rem;">
      Adjust demographic features to generate prediction
    </div>
    """, unsafe_allow_html=True)

    user_inputs = {}

    st.markdown('<div class="sidebar-header">👤 Personal</div>', unsafe_allow_html=True)
    for feat in ["Age", "Gender", "Marital_Status", "Number_of_Dependents", "Household_Size"]:
        meta = FEATURE_META[feat]
        label = feat.replace("_", " ")
        if meta["type"] == "slider":
            user_inputs[feat] = st.slider(label, meta["min"], meta["max"], meta["default"], meta["step"])
        else:
            idx = st.selectbox(label, range(len(meta["options"])), index=meta["default"],
                               format_func=lambda i, m=meta: m["labels"][i])
            user_inputs[feat] = meta["options"][idx]

    st.markdown('<div class="sidebar-header">💼 Employment</div>', unsafe_allow_html=True)
    for feat in ["Occupation", "Employment_Status", "Education_Level", "Work_Experience"]:
        meta = FEATURE_META[feat]
        label = feat.replace("_", " ")
        if meta["type"] == "slider":
            user_inputs[feat] = st.slider(label, meta["min"], meta["max"], meta["default"], meta["step"])
        else:
            idx = st.selectbox(label, range(len(meta["options"])), index=meta["default"],
                               format_func=lambda i, m=meta: m["labels"][i])
            user_inputs[feat] = meta["options"][idx]

    st.markdown('<div class="sidebar-header">🏠 Lifestyle</div>', unsafe_allow_html=True)
    for feat in ["Location", "Homeownership_Status", "Type_of_Housing", "Primary_Mode_of_Transportation"]:
        meta = FEATURE_META[feat]
        label = feat.replace("_", " ")
        if meta["type"] == "slider":
            user_inputs[feat] = st.slider(label, meta["min"], meta["max"], meta["default"], meta["step"])
        else:
            idx = st.selectbox(label, range(len(meta["options"])), index=meta["default"],
                               format_func=lambda i, m=meta: m["labels"][i])
            user_inputs[feat] = meta["options"][idx]

    st.markdown('<div class="sidebar-header">📈 Financial Signal</div>', unsafe_allow_html=True)
    meta = FEATURE_META["Income_log"]
    user_inputs["Income_log"] = st.slider("Income (log scale)", meta["min"], meta["max"],
                                           meta["default"], meta["step"])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡  Run Prediction")

# ── Prediction ────────────────────────────────────────────────────────────────
input_vector = np.array([[user_inputs[f] for f in feature_names]])
prediction = model.predict(input_vector)[0]

# ── Left column: prediction + waterfall ──────────────────────────────────────
with left_col:
    st.markdown(f"""
    <div class="prediction-box">
      <div class="pred-label">Predicted Output</div>
      <div class="pred-value"><span class="pred-unit">₹ </span>{prediction:,.0f}</div>
      <div style="color:#8492a6;font-size:0.82rem;margin-top:1rem;font-family:'DM Mono',monospace;">
        β₀ + Σ(βᵢ · xᵢ)  =  {prediction:,.2f}
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title"><span class="dot"></span> Feature Contribution (Waterfall)</div>',
                unsafe_allow_html=True)

    # Waterfall: contribution of each feature for this prediction
    contributions = coef * input_vector[0]
    sorted_idx = np.argsort(contributions)
    sorted_feats = [feature_names[i].replace("_", " ") for i in sorted_idx]
    sorted_contribs = contributions[sorted_idx]
    colors = ["#2ec4b6" if v >= 0 else "#e8663d" for v in sorted_contribs]

    fig_wf = go.Figure(go.Bar(
        x=sorted_contribs,
        y=sorted_feats,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+,.1f}" for v in sorted_contribs],
        textposition='outside',
        textfont=dict(family="DM Mono", size=10, color="#8492a6"),
        hovertemplate='<b>%{y}</b><br>Contribution: %{x:,.2f}<extra></extra>',
    ))
    fig_wf.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family="DM Sans", color="#8492a6"),
        margin=dict(l=10, r=80, t=10, b=10),
        height=460,
        xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)',
                   zeroline=True, zerolinecolor='rgba(255,255,255,0.15)',
                   tickfont=dict(family="DM Mono", size=9)),
        yaxis=dict(showgrid=False, tickfont=dict(size=11)),
        hoverlabel=dict(bgcolor="#1a2236", font_color="#e8edf5"),
    )
    st.plotly_chart(fig_wf, use_container_width=True, config={"displayModeBar": False})

# ── Right column: tabs with charts ───────────────────────────────────────────
with right_col:
    tab1, tab2, tab3 = st.tabs(["📊  Feature Importance", "🔢  Coefficients Table", "🌡️  Correlation Heatmap"])

    # ── Tab 1: Feature importance ─────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-title"><span class="dot"></span> Absolute Coefficient Importance</div>',
                    unsafe_allow_html=True)

        abs_coef = np.abs(coef)
        imp_df = pd.DataFrame({
            "Feature": [f.replace("_", " ") for f in feature_names],
            "Importance": abs_coef,
            "Coefficient": coef,
            "Direction": ["Positive ▲" if c > 0 else "Negative ▼" for c in coef],
        }).sort_values("Importance", ascending=True)

        bar_colors = ["#2ec4b6" if c > 0 else "#e8663d" for c in imp_df["Coefficient"]]

        fig_imp = go.Figure()
        fig_imp.add_trace(go.Bar(
            x=imp_df["Importance"],
            y=imp_df["Feature"],
            orientation='h',
            marker=dict(
                color=bar_colors,
                line=dict(width=0),
                opacity=0.88,
            ),
            text=[f"{v:,.1f}" for v in imp_df["Importance"]],
            textposition='outside',
            textfont=dict(family="DM Mono", size=10, color="#8492a6"),
            hovertemplate='<b>%{y}</b><br>|Coefficient|: %{x:,.2f}<br>Raw: %{customdata:,.2f}<extra></extra>',
            customdata=imp_df["Coefficient"],
        ))

        # Add gradient-like effect with a second trace for pattern
        fig_imp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family="DM Sans", color="#8492a6"),
            margin=dict(l=10, r=80, t=10, b=30),
            height=460,
            xaxis=dict(
                title=dict(text="| Coefficient |", font=dict(size=11)),
                showgrid=True, gridcolor='rgba(255,255,255,0.05)',
                zeroline=False,
                tickfont=dict(family="DM Mono", size=9),
            ),
            yaxis=dict(showgrid=False, tickfont=dict(size=11)),
            hoverlabel=dict(bgcolor="#1a2236", font_color="#e8edf5"),
        )

        # Legend annotation
        fig_imp.add_annotation(
            text="■ Positive effect  ■ Negative effect",
            xref="paper", yref="paper", x=1.0, y=-0.07,
            showarrow=False, align="right",
            font=dict(size=9, color="#8492a6", family="DM Sans"),
        )
        st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})

        # Small legend
        c1, c2 = st.columns(2)
        c1.markdown("""<div style="display:flex;align-items:center;gap:8px;font-size:0.8rem;color:#8492a6;">
            <div style="width:12px;height:12px;background:#2ec4b6;border-radius:3px;"></div>Positive coefficient
        </div>""", unsafe_allow_html=True)
        c2.markdown("""<div style="display:flex;align-items:center;gap:8px;font-size:0.8rem;color:#8492a6;">
            <div style="width:12px;height:12px;background:#e8663d;border-radius:3px;"></div>Negative coefficient
        </div>""", unsafe_allow_html=True)

    # ── Tab 2: Coefficients table ─────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-title"><span class="dot"></span> Model Coefficients</div>',
                    unsafe_allow_html=True)

        coef_df = pd.DataFrame({
            "Feature": [f.replace("_", " ") for f in feature_names],
            "Coefficient (β)": [f"{c:+,.4f}" for c in coef],
            "|β|": [f"{abs(c):,.4f}" for c in coef],
            "Direction": ["▲ Positive" if c > 0 else "▼ Negative" for c in coef],
            "Your Input (x)": [f"{user_inputs[f]}" for f in feature_names],
            "Contribution (β·x)": [f"{c*user_inputs[f]:+,.2f}" for c, f in zip(coef, feature_names)],
        }).sort_values("|β|", ascending=False).reset_index(drop=True)

        st.dataframe(
            coef_df,
            use_container_width=True,
            height=430,
            hide_index=True,
        )

        st.markdown(f"""
        <div style="background:rgba(245,166,35,0.07);border:1px solid rgba(245,166,35,0.2);
             border-radius:10px;padding:1rem 1.4rem;margin-top:1rem;">
          <span style="font-family:'DM Mono',monospace;font-size:0.8rem;color:#f5a623;">Intercept (β₀)</span>
          <span style="font-family:'DM Mono',monospace;font-size:0.9rem;color:#e8edf5;margin-left:1rem;">{intercept:+,.4f}</span>
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 3: Coefficient heatmap ────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title"><span class="dot"></span> Coefficient Magnitude Heatmap</div>',
                    unsafe_allow_html=True)

        # 2D grid heatmap of coefficients
        n = len(feature_names)
        grid_cols = 4
        grid_rows = int(np.ceil(n / grid_cols))
        padded = feature_names + [""] * (grid_rows * grid_cols - n)
        padded_coef = list(coef) + [0.0] * (grid_rows * grid_cols - n)

        z = np.array(padded_coef).reshape(grid_rows, grid_cols)
        text_labels = np.array([f.replace("_", "\n") for f in padded]).reshape(grid_rows, grid_cols)

        fig_heat = go.Figure(go.Heatmap(
            z=z,
            text=text_labels,
            texttemplate="%{text}",
            textfont=dict(size=9, family="DM Sans"),
            colorscale=[
                [0.0,  "#e8663d"],
                [0.5,  "#1a2236"],
                [1.0,  "#2ec4b6"],
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text="Coefficient", font=dict(size=11, color="#8492a6")),
                tickfont=dict(family="DM Mono", size=9, color="#8492a6"),
                bgcolor="rgba(0,0,0,0)",
                bordercolor="rgba(255,255,255,0.1)",
            ),
            hovertemplate='Feature: %{text}<br>Coefficient: %{z:,.2f}<extra></extra>',
        ))
        fig_heat.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family="DM Sans", color="#8492a6"),
            margin=dict(l=10, r=20, t=10, b=10),
            height=360,
            xaxis=dict(showticklabels=False, showgrid=False),
            yaxis=dict(showticklabels=False, showgrid=False),
            hoverlabel=dict(bgcolor="#1a2236", font_color="#e8edf5"),
        )
        st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

        # Donut chart: positive vs negative share
        pos_sum = float(np.sum(np.abs(coef[coef > 0])))
        neg_sum = float(np.sum(np.abs(coef[coef < 0])))

        fig_donut = go.Figure(go.Pie(
            values=[pos_sum, neg_sum],
            labels=["Positive Coefficients", "Negative Coefficients"],
            hole=0.62,
            marker=dict(colors=["#2ec4b6", "#e8663d"], line=dict(width=0)),
            textfont=dict(family="DM Sans", size=11),
            hovertemplate='%{label}<br>Total |β|: %{value:,.1f}<br>Share: %{percent}<extra></extra>',
        ))
        fig_donut.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family="DM Sans", color="#8492a6"),
            margin=dict(l=10, r=10, t=20, b=10),
            height=240,
            legend=dict(font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
            annotations=[dict(
                text=f"<b>{len(feature_names)}</b><br><span style='font-size:10px'>features</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="#e8edf5", family="DM Serif Display"),
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center;
     color:#4a5568;font-size:0.72rem;font-family:'DM Mono',monospace;padding-bottom:1rem;">
  <span>sklearn · LinearRegression · 14 features · Real-time inference</span>
  <span>Income Prediction Intelligence · ML Dashboard</span>
</div>
""", unsafe_allow_html=True)

#python -m streamlit run app.py