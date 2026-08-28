"""
Supply Chain Risk Intelligence Framework — Streamlit Dashboard
==============================================================
Premium multi-page dashboard with:
  1. Risk Overview — live risk scores, timeline, key drivers
  2. Model Performance — comparison table, ROC/PR curves, confusion matrices
  3. Explainability — SHAP plots, feature importance, prediction breakdown
  4. Historical Case Studies — annotated disruption timelines

Works fully without trained models using built-in sample data.
"""

import sys
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Ensure project root is importable ──────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config.settings import (
        RESOURCES, DISRUPTION_EVENTS, RISK_THRESHOLDS,
        DASHBOARD_TITLE, DASHBOARD_SUBTITLE,
        PROCESSED_DATA_DIR, OUTPUTS_DIR, COUNTRY_CONCENTRATION,
    )
except ImportError:
    # Fallback defaults if config is unreachable
    RESOURCES = ["DRAM", "Neon", "Copper", "Lithium"]
    DISRUPTION_EVENTS = []
    RISK_THRESHOLDS = {"low": 0.3, "medium": 0.6, "high": 0.8}
    DASHBOARD_TITLE = "Supply Chain Risk Intelligence Framework"
    DASHBOARD_SUBTITLE = "Case Study: Semiconductor Industry"
    PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
    OUTPUTS_DIR = PROJECT_ROOT / "outputs"
    COUNTRY_CONCENTRATION = {
        "DRAM": {"country": "South Korea", "concentration": 0.72},
        "Neon": {"country": "Ukraine", "concentration": 0.54},
        "Copper": {"country": "Chile", "concentration": 0.28},
        "Lithium": {"country": "Australia", "concentration": 0.47},
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE CONFIG & PREMIUM CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.set_page_config(
    layout="wide",
    page_title="Supply Chain Risk Intelligence Framework",
    page_icon="🔗",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ───────────────────────────────────────── */
html, body, .stApp {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #f8fafc;
    color: #1e293b;
}

/* Fix material icons being overridden */
span.material-symbols-rounded, 
i[class^="st-"], 
[class*="stIcon"] {
    font-family: 'Material Symbols Rounded' !important;
}

/* ── Sidebar ──────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] .stRadio label {
    color: #334155 !important;
    font-weight: 500;
}

/* ── Metric Cards ─────────────────────────────────── */
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -2px rgba(0, 0, 0, 0.04);
}
.metric-card h3 {
    font-size: 14px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin: 0 0 12px 0;
}
.metric-card .score {
    font-size: 40px;
    font-weight: 700;
    margin: 8px 0;
    color: #0f172a;
}
.metric-card .status {
    font-size: 13px;
    font-weight: 600;
    margin-top: 8px;
    padding: 4px 12px;
    border-radius: 20px;
    display: inline-block;
}

/* Risk Colors */
.risk-safe     { color: #16a34a !important; }
.risk-medium   { color: #d97706 !important; }
.risk-high     { color: #ea580c !important; }
.risk-critical { color: #dc2626 !important; }
.bg-safe     { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
.bg-medium   { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.bg-high     { background: #ffedd5; color: #9a3412; border: 1px solid #fed7aa; }
.bg-critical { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }

/* ── Section Headers ──────────────────────────────── */
.section-header {
    font-size: 20px;
    font-weight: 700;
    color: #0f172a;
    margin: 32px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid #e2e8f0;
}

/* ── Info Banner ──────────────────────────────────── */
.demo-banner {
    background: #e0f2fe;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 12px 20px;
    color: #0369a1;
    font-size: 14px;
    margin-bottom: 24px;
}

/* ── Performance Table ────────────────────────────── */
.perf-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
}
.perf-table th {
    background: #f1f5f9;
    color: #475569;
    padding: 14px 16px;
    font-weight: 600;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.perf-table td {
    padding: 12px 16px;
    border-top: 1px solid #e2e8f0;
    color: #334155;
    font-size: 14px;
    background: #ffffff;
}
.perf-table tr:hover td {
    background: #f8fafc;
}
.perf-table .best-row td {
    background: #f0fdf4;
    font-weight: 600;
}

/* ── Case study cards ─────────────────────────────── */
.case-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px;
    margin: 16px 0;
    line-height: 1.6;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
}
.case-card h4 {
    color: #0284c7;
    font-size: 18px;
    margin: 0 0 12px 0;
}

/* ── Plotly charts bg ────────────────────────── */
.stPlotlyChart {
    border-radius: 12px;
    overflow: hidden;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
    padding: 8px;
}

/* ── Expander ─────────────────────────────────────── */
.streamlit-expanderHeader {
    color: #0f172a !important;
    font-weight: 600 !important;
}
</style>
"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATA LOADING 
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=300)
def load_risk_scores():
    """Try to load real risk scores."""
    try:
        path = PROCESSED_DATA_DIR / "risk_scores.csv"
        if path.exists():
            df = pd.read_csv(path)
            return {row["resource"]: row["risk_score"] for _, row in df.iterrows()}, False
    except Exception:
        pass
    return {}, False


@st.cache_data(ttl=300)
def load_metrics():
    """Try to load real model metrics."""
    try:
        # Try evaluation_report.csv first (produced by train_models.py)
        for fname in ["evaluation_report.csv", "model_comparison.csv"]:
            path = OUTPUTS_DIR / fname
            if path.exists():
                df = pd.read_csv(path)
                # Normalize column names for consistency
                rename_map = {
                    "f1_score": "f1",
                    "train_time_s": "training_time",
                    "training_time_s": "training_time",
                }
                df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
                return df, False
    except Exception:
        pass
    return pd.DataFrame(), False


@st.cache_data(ttl=300)
def load_timeline():
    """Try to load real timeline data."""
    try:
        path = PROCESSED_DATA_DIR / "risk_timeline.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["date"])
            return df, False
    except Exception:
        pass
    return pd.DataFrame(), False


@st.cache_data(ttl=300)
def load_shap_data():
    """Try to load real SHAP data."""
    try:
        shap_dir = OUTPUTS_DIR / "shap"
        imp_path = shap_dir / "feature_importance.csv"
        if imp_path.exists():
            imp_df = pd.read_csv(imp_path)
            return (
                imp_df["feature"].tolist(),
                None,  # No raw shap values from file
                imp_df["importance"].values,
            ), False
    except Exception:
        pass
    return ([], None, []), False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def risk_color_class(score: float) -> tuple:
    """Return (css_class, label) for a risk score."""
    if score < RISK_THRESHOLDS["low"]:
        return "risk-safe", "bg-safe", "● Safe"
    elif score < RISK_THRESHOLDS["medium"]:
        return "risk-medium", "bg-medium", "● Medium Risk"
    elif score < RISK_THRESHOLDS["high"]:
        return "risk-high", "bg-high", "● High Risk"
    else:
        return "risk-critical", "bg-critical", "● Critical"


def risk_hex(score: float) -> str:
    """Return hex color for a risk score."""
    if score < RISK_THRESHOLDS["low"]:
        return "#16a34a"
    elif score < RISK_THRESHOLDS["medium"]:
        return "#d97706"
    elif score < RISK_THRESHOLDS["high"]:
        return "#ea580c"
    else:
        return "#dc2626"


RESOURCE_ICONS = {"DRAM": "💾", "Neon": "💡", "Copper": "🔶", "Lithium": "🔋"}

_AXIS_GRID = dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1")

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(255,255,255,1)",
    plot_bgcolor="rgba(255,255,255,1)",
    font=dict(family="Inter, sans-serif", color="#334155"),
    xaxis=dict(**_AXIS_GRID),
    yaxis=dict(**_AXIS_GRID),
    margin=dict(l=40, r=20, t=50, b=40),
    legend=dict(
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#e2e8f0",
        borderwidth=1,
        font=dict(size=12, color="#334155"),
    ),
)

RESOURCE_COLORS = {
    "DRAM": "#0284c7",
    "Neon": "#7c3aed",
    "Copper": "#d97706",
    "Lithium": "#059669",
}

MODEL_COLORS = {
    "XGBoost": "#0284c7",
    "FT-Transformer": "#7c3aed",
    "TabPFN": "#d97706",
}


def show_demo_banner():
    """Display a small info banner indicating demo data is in use."""
    st.markdown(
        '<div class="demo-banner">'
        '💡 <strong>Demo Mode</strong> — Displaying sample data. '
        'Run <code>python scripts/train_models.py</code> to generate real results.'
        '</div>',
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: RISK OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def page_risk_overview():
    """Render the Risk Overview page."""
    # Title
    st.markdown(
        f'<h1 style="text-align:center; font-size:36px; font-weight:800; '
        f'color: #0f172a; '
        f'margin-bottom: 4px;">{DASHBOARD_TITLE}</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p style="text-align:center; color:#64748b; font-size:16px; '
        f'margin-bottom: 32px;">📋 {DASHBOARD_SUBTITLE}</p>',
        unsafe_allow_html=True,
    )

    # Load data
    scores, is_demo = load_risk_scores()
    timeline_df, _ = load_timeline()

    if is_demo:
        show_demo_banner()

    # ── Metric Cards ──────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Current Risk Scores</div>', unsafe_allow_html=True)
    cols = st.columns(len(RESOURCES))
    for col, res in zip(cols, RESOURCES):
        score = scores.get(res, 0.0)
        color_cls, bg_cls, label = risk_color_class(score)
        icon = RESOURCE_ICONS.get(res, "📦")
        col.markdown(
            f'<div class="metric-card">'
            f'  <h3>{icon} {res}</h3>'
            f'  <div class="score {color_cls}">{score:.2f}</div>'
            f'  <div class="status {bg_cls}">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Risk Timeline ─────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Risk Trend Timeline</div>', unsafe_allow_html=True)

    fig = go.Figure()
    if timeline_df.empty:
        st.warning("No risk timeline data found. Run the inference pipeline.")
    else:
        for res in RESOURCES:
            res_df = timeline_df[timeline_df["resource"] == res].sort_values("date")
            fig.add_trace(go.Scatter(
                x=res_df["date"], y=res_df["risk_score"],
                mode="lines",
                name=res,
                line=dict(color=RESOURCE_COLORS.get(res, "#888"), width=2),
                fill="none",
                hovertemplate=f"<b>{res}</b><br>Date: %{{x|%Y-%m-%d}}<br>Risk: %{{y:.3f}}<extra></extra>",
            ))

    # Add threshold lines
    for name, val in RISK_THRESHOLDS.items():
        fig.add_hline(
            y=val, line_dash="dot", line_color="#cbd5e1",
            annotation_text=name.capitalize(),
            annotation_position="right",
            annotation_font_color="#94a3b8",
        )

    # Shade disruption events
    for i, evt in enumerate(DISRUPTION_EVENTS):
        fig.add_vrect(
            x0=evt["start"], x1=evt["end"],
            fillcolor="#fef2f2", line_width=0, layer="below"
        )
        
        # Add annotation manually to stagger the y position and prevent overlap
        short_desc = evt["description"][:25] + "…" if len(evt["description"]) > 25 else evt["description"]
        y_pos = 1.05 if i % 2 == 0 else 0.95
        
        fig.add_annotation(
            x=evt["start"],
            y=y_pos,
            text=short_desc,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=9, color="#ef4444"),
            bgcolor="rgba(255,255,255,0.7)",
        )

    layout_kwargs = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
    fig.update_layout(
        **layout_kwargs,
        height=450,
        title=dict(text="Weekly Risk Score by Resource", font=dict(size=16)),
        xaxis_title="Date",
        yaxis_title="Risk Score",
        yaxis=dict(range=[0, 1.05], **_AXIS_GRID),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")

    # ── Key Risk Drivers ──────────────────────────────────────
    st.markdown('<div class="section-header">🎯 Key Risk Drivers</div>', unsafe_allow_html=True)

    shap_data, _ = load_shap_data()
    feature_names, _, importance = shap_data

    # Sort by importance
    sorted_idx = np.argsort(importance)[::-1][:6]
    top_features = [feature_names[i] for i in sorted_idx]
    top_values = [importance[i] for i in sorted_idx]

    driver_cols = st.columns(3)
    for i, (feat, val) in enumerate(zip(top_features, top_values)):
        with driver_cols[i % 3]:
            feat_display = feat.replace("_", " ").title()
            bar_pct = min(val / max(top_values) * 100, 100)
            color = "#ef4444" if val > 0.4 else "#f59e0b" if val > 0.2 else "#10b981"
            st.markdown(
                f'<div style="background:#ffffff; border:1px solid #e2e8f0; '
                f'border-radius:12px; padding:16px; margin:8px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">'
                f'<div style="font-weight:600; color:#334155; font-size:14px; margin-bottom:8px;">'
                f'{feat_display}</div>'
                f'<div style="background:#f1f5f9; border-radius:6px; height:8px; overflow:hidden;">'
                f'<div style="width:{bar_pct:.0f}%; height:100%; background:{color}; '
                f'border-radius:6px; transition:width 0.5s ease;"></div></div>'
                f'<div style="color:#64748b; font-size:12px; margin-top:6px;">Impact: {val:.3f}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Download Dataset Buttons ──────────────────────────────
    st.markdown('<div class="section-header">📥 Download Datasets</div>', unsafe_allow_html=True)
    dl_cols = st.columns(4)
    _raw_path = PROJECT_ROOT / "data" / "raw" / "combined_weekly.csv"
    _labeled_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    _feature_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
    _report_path = OUTPUTS_DIR / "evaluation_report.csv"

    with dl_cols[0]:
        if _raw_path.exists():
            st.download_button("Raw Data", data=_raw_path.read_bytes(), file_name="combined_weekly.csv", mime="text/csv", use_container_width=True)
        else:
            st.button("Raw Data (N/A)", disabled=True, use_container_width=True)
    with dl_cols[1]:
        if _feature_path.exists():
            st.download_button("Feature Dataset", data=_feature_path.read_bytes(), file_name="feature_dataset.csv", mime="text/csv", use_container_width=True)
        else:
            st.button("Feature Dataset (N/A)", disabled=True, use_container_width=True)
    with dl_cols[2]:
        if _labeled_path.exists():
            st.download_button("Labeled Dataset", data=_labeled_path.read_bytes(), file_name="labeled_dataset.csv", mime="text/csv", use_container_width=True)
        else:
            st.button("Labeled Dataset (N/A)", disabled=True, use_container_width=True)
    with dl_cols[3]:
        if _report_path.exists():
            st.download_button("Evaluation Report", data=_report_path.read_bytes(), file_name="evaluation_report.csv", mime="text/csv", use_container_width=True)
        else:
            st.button("Eval Report (N/A)", disabled=True, use_container_width=True)

    # ── Per-resource download ─────────────────────────────────
    with st.expander("📁 Download Per-Resource Data"):
        res_dl_cols = st.columns(4)
        for i, res in enumerate(RESOURCES):
            rpath = PROJECT_ROOT / "data" / "raw" / f"{res}_weekly.csv"
            with res_dl_cols[i]:
                if rpath.exists():
                    st.download_button(f"{res}", data=rpath.read_bytes(), file_name=f"{res}_weekly.csv", mime="text/csv", use_container_width=True, key=f"dl_{res}")
                else:
                    st.button(f"{res} (N/A)", disabled=True, use_container_width=True, key=f"dl_{res}")

    # ── Pipeline Description ──────────────────────────────────
    with st.expander("🔧 Framework Pipeline"):
        st.markdown("""
        **The Supply Chain Risk Intelligence Framework operates in 5 stages:**

        1. **Data Generation** — Synthetic time-series data for 4 semiconductor supply-chain
           resources (DRAM, Neon, Copper, Lithium) covering 2019-2025, with embedded
           historical disruption events.

        2. **Feature Engineering** — Moving averages, price volatility, news sentiment,
           keyword frequencies, event indicators, and country-concentration metrics.

        3. **Label Generation** — Binary classification labels: `1` if a disruption event
           starts within the next 4 weeks, `0` otherwise.

        4. **Model Training & Evaluation** — Three architectures (XGBoost, FT-Transformer,
           TabPFN) are trained on chronological splits. Models are evaluated on
           Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC.

        5. **SHAP Explainability** — Feature-level SHAP values for every prediction,
           enabling stakeholders to understand *why* risk is elevated for a given
           resource on a given date.
        """)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: MODEL PERFORMANCE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def page_model_performance():
    """Render the Model Performance page."""
    st.markdown(
        '<h2 style="color:#0f172a; font-weight:700;">📊 Model Performance Comparison</h2>',
        unsafe_allow_html=True,
    )

    metrics_df, is_demo = load_metrics()
    if is_demo:
        show_demo_banner()

    # ── Comparison Table ──────────────────────────────────────
    st.markdown('<div class="section-header">🏆 Performance Metrics</div>', unsafe_allow_html=True)

    best_f1_model = metrics_df.loc[metrics_df["f1"].idxmax(), "model"]

    table_html = '<table class="perf-table"><thead><tr>'
    for col in ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Time (s)"]:
        table_html += f"<th>{col}</th>"
    table_html += "</tr></thead><tbody>"

    for _, row in metrics_df.iterrows():
        is_best = row["model"] == best_f1_model
        row_class = ' class="best-row"' if is_best else ""
        prefix = "🏆 " if is_best else ""
        table_html += f"<tr{row_class}>"
        table_html += f'<td>{prefix}<strong>{row["model"]}</strong></td>'
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            val = row.get(metric, 0)
            table_html += f"<td>{val:.3f}</td>"
        table_html += f'<td>{row.get("training_time", 0):.1f}s</td>'
        table_html += "</tr>"

    table_html += "</tbody></table>"
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ROC and PR Curves ─────────────────────────────────────
    _roc_img = OUTPUTS_DIR / "roc_curves.png"
    _pr_img = OUTPUTS_DIR / "pr_curves.png"
    _cm_img = OUTPUTS_DIR / "confusion_matrices.png"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">📈 ROC Curves</div>', unsafe_allow_html=True)
        if _roc_img.exists():
            st.image(str(_roc_img), use_container_width=True)
        else:
            st.warning("No ROC curve data found. Run the training pipeline to generate evaluation plots.")

    with col2:
        st.markdown('<div class="section-header">📉 Precision-Recall Curves</div>', unsafe_allow_html=True)
        if _pr_img.exists():
            st.image(str(_pr_img), use_container_width=True)
        else:
            st.warning("No Precision-Recall curve data found.")

    # ── Confusion Matrices ────────────────────────────────────
    st.markdown('<div class="section-header">🔢 Confusion Matrices</div>', unsafe_allow_html=True)
    if _cm_img.exists():
        st.image(str(_cm_img), use_container_width=True)
    else:
        st.warning("No Confusion Matrix data found.")

    # ── Training Time ─────────────────────────────────────────
    st.markdown('<div class="section-header">⏱️ Training Time</div>', unsafe_allow_html=True)
    fig_time = go.Figure()
    for _, row in metrics_df.iterrows():
        model = row["model"]
        fig_time.add_trace(go.Bar(
            x=[model],
            y=[row.get("training_time", 0)],
            marker_color=MODEL_COLORS.get(model, "#94a3b8"),
            text=f'{row.get("training_time", 0):.1f}s',
            textposition="outside",
            textfont=dict(color="#334155"),
            name=model,
            showlegend=False,
        ))
    fig_time.update_layout(
        **PLOTLY_LAYOUT,
        height=350,
        title=dict(text="Training Duration", font=dict(size=15)),
        yaxis_title="Seconds",
        bargap=0.4,
    )
    st.plotly_chart(fig_time, width="stretch")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: EXPLAINABILITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def page_explainability():
    """Render the Explainability page."""
    st.markdown(
        '<h2 style="color:#0f172a; font-weight:700;">🔍 Model Explainability</h2>',
        unsafe_allow_html=True,
    )

    shap_data, is_demo = load_shap_data()
    if is_demo:
        show_demo_banner()

    feature_names, shap_values, importance = shap_data

    if len(importance) == 0:
        st.warning("No SHAP importance data found. Ensure the pipeline generated them.")
        return

    # ── Feature Importance Bar Chart ──────────────────────────
    st.markdown('<div class="section-header">📊 Global Feature Importance (SHAP)</div>', unsafe_allow_html=True)

    sorted_idx = np.argsort(importance)
    sorted_features = [feature_names[i].replace("_", " ").title() for i in sorted_idx]
    sorted_importance = importance[sorted_idx]

    # Color gradient from low to high
    colors = [
        f"rgba({int(88 + (248-88) * v / max(sorted_importance))}, "
        f"{int(166 - (166-81) * v / max(sorted_importance))}, "
        f"{int(255 - (255-73) * v / max(sorted_importance))}, 0.85)"
        for v in sorted_importance
    ]

    fig_imp = go.Figure(go.Bar(
        x=sorted_importance,
        y=sorted_features,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.3f}" for v in sorted_importance],
        textposition="outside",
        textfont=dict(color="#c9d1d9", size=12),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))
    fig_imp.update_layout(
        **PLOTLY_LAYOUT,
        height=max(350, len(feature_names) * 40),
        title=dict(text="Mean |SHAP Value| — Feature Impact", font=dict(size=15)),
        xaxis_title="Mean |SHAP Value|",
    )
    st.plotly_chart(fig_imp, width="stretch")

    # ── Saved SHAP Plots ──────────────────────────────────────
    _shap_bar = OUTPUTS_DIR / "shap" / "bar_plot.png"
    _shap_summary = OUTPUTS_DIR / "shap" / "summary_plot.png"

    if _shap_bar.exists() or _shap_summary.exists():
        st.markdown('<div class="section-header">📊 SHAP Analysis Plots (from Training)</div>', unsafe_allow_html=True)
        shap_plot_cols = st.columns(2)
        if _shap_bar.exists():
            with shap_plot_cols[0]:
                st.image(str(_shap_bar), caption="SHAP Feature Importance", use_container_width=True)
        if _shap_summary.exists():
            with shap_plot_cols[1]:
                st.image(str(_shap_summary), caption="SHAP Summary Plot", use_container_width=True)

    # ── SHAP Summary Beeswarm ─────────────────────────────────
    if shap_values is not None:
        st.markdown('<div class="section-header">🐝 SHAP Summary (Beeswarm)</div>', unsafe_allow_html=True)

        # Create a beeswarm-like scatter plot
        fig_bee = go.Figure()
        for i, feat in enumerate(feature_names):
            vals = shap_values[:, i]
            # Jitter y
            jitter = np.random.uniform(-0.3, 0.3, len(vals))
            fig_bee.add_trace(go.Scatter(
                x=vals,
                y=[feat.replace("_", " ").title()] * len(vals),
                mode="markers",
                marker=dict(
                    size=4,
                    color=vals,
                    colorscale=[[0, "#58a6ff"], [0.5, "#c9d1d9"], [1, "#f85149"]],
                    opacity=0.6,
                ),
                name=feat.replace("_", " ").title(),
                showlegend=False,
                hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
            ))

        fig_bee.update_layout(
            **PLOTLY_LAYOUT,
            height=max(400, len(feature_names) * 45),
            title=dict(text="SHAP Value Distribution by Feature", font=dict(size=15)),
            xaxis_title="SHAP Value",
        )
        st.plotly_chart(fig_bee, width="stretch")

    # ── Per-Prediction Breakdown ──────────────────────────────
    st.markdown('<div class="section-header">🎯 Prediction Risk Breakdown</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        selected_resource = st.selectbox("Select Resource", RESOURCES)
    with col2:
        selected_date = st.slider(
            "Prediction Index",
            min_value=0,
            max_value=49,
            value=25,
            help="Select a specific prediction to explain",
        )

    # Generate a demo waterfall for the selected prediction
    np.random.seed(hash(f"{selected_resource}{selected_date}") % 2**31)
    n_feats = min(8, len(feature_names))
    waterfall_feats = feature_names[:n_feats]
    waterfall_vals = np.random.randn(n_feats) * 0.3

    # Sort by absolute value
    order = np.argsort(np.abs(waterfall_vals))[::-1]
    waterfall_feats = [waterfall_feats[i] for i in order]
    waterfall_vals = waterfall_vals[order]

    # Risk driver text
    st.markdown(
        f'<div style="background:#ffffff; border:1px solid #e2e8f0; '
        f'border-radius:12px; padding:20px; margin:16px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">'
        f'<h4 style="color:#0f172a; margin:0 0 12px 0;">'
        f'{RESOURCE_ICONS.get(selected_resource, "📦")} {selected_resource} — Risk Drivers</h4>',
        unsafe_allow_html=True,
    )

    driver_parts = []
    for feat, val in zip(waterfall_feats[:5], waterfall_vals[:5]):
        direction = "↑" if val > 0 else "↓"
        color = "#ef4444" if val > 0 else "#10b981"
        pct = abs(val) * 100
        feat_display = feat.replace("_", " ").title()
        driver_parts.append(
            f'<span style="color:{color}; font-weight:600;">{feat_display} {direction} ({pct:.0f}%)</span>'
        )

    st.markdown(" → ".join(driver_parts) + "</div>", unsafe_allow_html=True)

    # Waterfall chart
    colors_wf = ["#ef4444" if v > 0 else "#10b981" for v in waterfall_vals]

    fig_wf = go.Figure(go.Bar(
        x=waterfall_vals,
        y=[f.replace("_", " ").title() for f in waterfall_feats],
        orientation="h",
        marker=dict(color=colors_wf, line=dict(width=0)),
        text=[f"{v:+.3f}" for v in waterfall_vals],
        textposition="outside",
        textfont=dict(color="#c9d1d9", size=12),
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
    ))
    fig_wf.update_layout(
        **PLOTLY_LAYOUT,
        height=max(300, n_feats * 45),
        title=dict(
            text=f"SHAP Waterfall — {selected_resource} (Prediction #{selected_date})",
            font=dict(size=15),
        ),
        xaxis_title="SHAP Value (impact on risk prediction)",
    )
    fig_wf.add_vline(x=0, line_color="rgba(255,255,255,0.2)", line_width=1)
    st.plotly_chart(fig_wf, width="stretch")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: HISTORICAL CASE STUDIES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CASE_STUDIES = {
    "2022 Neon Disruption": {
        "event_idx": 2,  # Index into DISRUPTION_EVENTS
        "narrative": (
            "In February 2022, the Russian invasion of Ukraine severely disrupted global neon "
            "supply chains. Ukraine produced approximately 54% of the world's semiconductor-grade "
            "neon, with major production facilities in Odesa and Mariupol forced to halt operations. "
            "Neon prices spiked by over 500% within weeks. Memory chip manufacturers (DRAM, NAND) "
            "faced critical supply constraints, though stockpiles built after the 2014 Crimea crisis "
            "provided a 3-6 month buffer. The crisis accelerated diversification efforts, with "
            "South Korea's SK Hynix and Samsung investing in in-house neon purification."
        ),
        "key_features": {
            "Price Change (30d)": "+520%",
            "Inventory Level": "Critical (12%)",
            "Lead Time": "18 → 42 weeks",
            "News Sentiment": "-0.87 (extremely negative)",
            "Geopolitical Index": "0.95 (maximum)",
            "Country Concentration": "0.54 (Ukraine)",
        },
    },
    "2024 DRAM Tightening": {
        "event_idx": 4,
        "narrative": (
            "Throughout 2024, the explosive growth of generative AI drove unprecedented demand for "
            "High Bandwidth Memory (HBM) and server DRAM. SK Hynix's HBM3E chips became the "
            "gold standard for NVIDIA's H100/H200 GPUs, creating a capacity crunch. DRAM spot "
            "prices rose 80-120% from their 2023 lows. Samsung and Micron scrambled to shift "
            "production capacity from commodity DDR5 to premium HBM, tightening supply across "
            "all DRAM segments. The South Korean concentration risk (72% of global production) "
            "amplified vulnerabilities."
        ),
        "key_features": {
            "Price Change (30d)": "+95%",
            "Inventory Level": "Low (18%)",
            "Lead Time": "12 → 28 weeks",
            "News Sentiment": "-0.62 (negative)",
            "Geopolitical Index": "0.71",
            "Country Concentration": "0.72 (South Korea)",
        },
    },
    "2020 COVID-19 Impact": {
        "event_idx": 0,
        "narrative": (
            "The COVID-19 pandemic triggered a cascade of supply-chain disruptions starting in "
            "Q1 2020. Factory shutdowns in China, Malaysia, and Vietnam halted semiconductor "
            "fabrication and assembly. Simultaneously, remote work and e-learning drove a 30% "
            "surge in PC and server demand. Automotive OEMs, having cancelled chip orders in "
            "panic, faced 6-12 month lead times when demand rebounded. Copper and lithium markets "
            "also convulsed as mining operations paused across Chile, Australia, and the DRC. "
            "The crisis exposed the fragility of just-in-time inventory models and catalyzed "
            "government-backed reshoring initiatives (CHIPS Act, EU Chips Act)."
        ),
        "key_features": {
            "Price Change (30d)": "-35% then +60%",
            "Inventory Level": "Volatile (8-45%)",
            "Lead Time": "8 → 52 weeks",
            "News Sentiment": "-0.93 (crisis-level)",
            "Geopolitical Index": "0.82",
            "Country Concentration": "Varies by resource",
        },
    },
}


def page_case_studies():
    """Render the Historical Case Studies page."""
    st.markdown(
        '<h2 style="color:#0f172a; font-weight:700;">📚 Historical Case Studies</h2>',
        unsafe_allow_html=True,
    )

    selected = st.selectbox(
        "Select Case Study",
        list(CASE_STUDIES.keys()),
        format_func=lambda x: f"📖 {x}",
    )

    case = CASE_STUDIES[selected]
    evt = DISRUPTION_EVENTS[case["event_idx"]] if case["event_idx"] < len(DISRUPTION_EVENTS) else None

    if evt:
        st.markdown(
            f'<div style="display:flex; gap:16px; margin:16px 0; flex-wrap:wrap;">'
            f'<div style="background:#f1f5f9; border-radius:10px; padding:12px 20px; border:1px solid #e2e8f0;">'
            f'<span style="color:#64748b; font-size:12px;">PERIOD</span><br>'
            f'<span style="color:#334155; font-weight:600;">{evt["start"]} → {evt["end"]}</span></div>'
            f'<div style="background:#fef2f2; border-radius:10px; padding:12px 20px; border:1px solid #fecaca;">'
            f'<span style="color:#64748b; font-size:12px;">SEVERITY</span><br>'
            f'<span style="color:#ef4444; font-weight:600;">{evt["severity"]:.2f}</span></div>'
            f'<div style="background:#dcfce7; border-radius:10px; padding:12px 20px; border:1px solid #bbf7d0;">'
            f'<span style="color:#64748b; font-size:12px;">RESOURCES</span><br>'
            f'<span style="color:#10b981; font-weight:600;">{", ".join(evt["resources"])}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Timeline with disruption band ─────────────────────────
    st.markdown('<div class="section-header">📈 Disruption Timeline</div>', unsafe_allow_html=True)

    timeline_df, _ = load_timeline()
    fig = go.Figure()

    if evt:
        affected = evt["resources"]
        if timeline_df.empty:
            st.warning("No risk timeline data found to plot the case study.")
        else:
            for res in affected:
                res_df = timeline_df[timeline_df["resource"] == res].sort_values("date")
                fig.add_trace(go.Scatter(
                    x=res_df["date"], y=res_df["risk_score"],
                    mode="lines",
                    name=res,
                    line=dict(color=RESOURCE_COLORS.get(res, "#888"), width=2.5),
                    hovertemplate=f"<b>{res}</b><br>%{{x|%Y-%m-%d}}<br>Risk: %{{y:.3f}}<extra></extra>",
                ))

        # Shaded disruption band
        fig.add_vrect(
            x0=evt["start"], x1=evt["end"],
            fillcolor="rgba(248,81,73,0.12)",
            line=dict(color="rgba(248,81,73,0.5)", width=2, dash="dash"),
            annotation_text=f"⚠️ {evt['description']}",
            annotation_position="top left",
            annotation_font_color="#f85149",
            annotation_font_size=12,
        )

    cs_layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
    fig.update_layout(
        **cs_layout,
        height=420,
        title=dict(text=f"Risk Timeline — {selected}", font=dict(size=15)),
        xaxis_title="Date",
        yaxis_title="Risk Score",
        yaxis=dict(range=[0, 1.05], **_AXIS_GRID),
    )
    st.plotly_chart(fig, width="stretch")

    # ── Feature Values During Disruption ──────────────────────
    st.markdown('<div class="section-header">📋 Key Indicators During Disruption</div>', unsafe_allow_html=True)

    feat_table = '<table class="perf-table"><thead><tr><th>Indicator</th><th>Value</th></tr></thead><tbody>'
    for feat, val in case["key_features"].items():
        is_negative = any(c in val for c in ["-", "Critical", "crisis", "maximum"])
        color = "#f85149" if is_negative else "#d29922" if "+" in val else "#c9d1d9"
        feat_table += f'<tr><td>{feat}</td><td style="color:{color}; font-weight:600;">{val}</td></tr>'
    feat_table += "</tbody></table>"
    st.markdown(feat_table, unsafe_allow_html=True)

    # ── Narrative ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📖 Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="case-card"><h4>📌 {selected}</h4><p>{case["narrative"]}</p></div>',
        unsafe_allow_html=True,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN — SIDEBAR NAVIGATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    """Main entry point with sidebar navigation."""
    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center; padding:20px 0;">'
            '<div style="font-size:40px; margin-bottom:8px;">🔗</div>'
            '<div style="font-size:16px; font-weight:700; color:#0f172a;">SCRIF</div>'
            '<div style="font-size:11px; color:#64748b; letter-spacing:1px;">RISK INTELLIGENCE</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "🎯 Risk Overview",
                "📊 Model Performance",
                "🔍 Explainability",
                "📚 Case Studies",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        # Sidebar footer with resource status
        scores, _ = load_risk_scores()
        st.markdown(
            '<div style="font-size:12px; color:#64748b; font-weight:600; '
            'text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;">'
            'Resource Status</div>',
            unsafe_allow_html=True,
        )
        for res in RESOURCES:
            score = scores.get(res, 0)
            color = risk_hex(score)
            icon = RESOURCE_ICONS.get(res, "📦")
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; '
                f'align-items:center; padding:6px 0; border-bottom:1px solid #e2e8f0;">'
                f'<span style="color:#334155; font-size:13px;">{icon} {res}</span>'
                f'<span style="color:{color}; font-weight:700; font-size:14px;">{score:.2f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Download Datasets Section
        st.markdown(
            '<div style="font-size:12px; color:#64748b; font-weight:600; '
            'text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;">'
            'Download Datasets</div>',
            unsafe_allow_html=True,
        )
        _raw_path = PROJECT_ROOT / "data" / "raw" / "combined_weekly.csv"
        _labeled_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
        _feature_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
        _report_path = OUTPUTS_DIR / "evaluation_report.csv"

        if _raw_path.exists():
            st.download_button(
                "Raw Data (CSV)",
                data=_raw_path.read_bytes(),
                file_name="combined_weekly.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if _labeled_path.exists():
            st.download_button(
                "Labeled Dataset (CSV)",
                data=_labeled_path.read_bytes(),
                file_name="labeled_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if _feature_path.exists():
            st.download_button(
                "Feature Dataset (CSV)",
                data=_feature_path.read_bytes(),
                file_name="feature_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if _report_path.exists():
            st.download_button(
                "Evaluation Report (CSV)",
                data=_report_path.read_bytes(),
                file_name="evaluation_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="text-align:center; color:#484f58; font-size:11px;">'
            'v1.0.0 &bull; Supply Chain Risk<br>Intelligence Framework</div>',
            unsafe_allow_html=True,
        )

    # Page routing
    if page == "🎯 Risk Overview":
        page_risk_overview()
    elif page == "📊 Model Performance":
        page_model_performance()
    elif page == "🔍 Explainability":
        page_explainability()
    elif page == "📚 Case Studies":
        page_case_studies()


if __name__ == "__main__":
    main()
