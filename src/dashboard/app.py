"""
Supply Chain Disruption Prediction — Interactive Streamlit Dashboard
====================================================================
Multi-page analytics dashboard backed exclusively by real pipeline outputs:
  1. Risk Overview       — Latest commodity scores, timeline, top SHAP drivers
  2. Model Performance   — Chronological benchmark metrics, ROC/PR, confusion matrices
  3. Explainability      — Real global SHAP importance & per-date TreeExplainer waterfall
  4. Case Studies        — Historical crisis timelines & observed dataset indicators
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    RESOURCES,
    DISRUPTION_EVENTS,
    RISK_THRESHOLDS,
    DASHBOARD_TITLE,
    DASHBOARD_SUBTITLE,
    PROCESSED_DATA_DIR,
    OUTPUTS_DIR,
)

st.set_page_config(
    layout="wide",
    page_title="Supply Chain Disruption Prediction",
    page_icon="🔗",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: #f8fafc; color: #1e293b; }

span.material-symbols-rounded,
i[class^="st-"],
[class*="stIcon"] { font-family: 'Material Symbols Rounded' !important; }

section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] .stRadio label {
    color: #334155 !important;
    font-weight: 500;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.03);
}
.metric-card h3 {
    font-size: 14px; font-weight: 600; color: #64748b;
    text-transform: uppercase; letter-spacing: 1.2px; margin: 0 0 12px 0;
}
.metric-card .score { font-size: 40px; font-weight: 700; margin: 8px 0; color: #0f172a; }
.metric-card .status {
    font-size: 13px; font-weight: 600; margin-top: 8px;
    padding: 4px 12px; border-radius: 20px; display: inline-block;
}

.risk-safe     { color: #16a34a !important; }
.risk-medium   { color: #d97706 !important; }
.risk-high     { color: #ea580c !important; }
.risk-critical { color: #dc2626 !important; }
.bg-safe       { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }
.bg-medium     { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
.bg-high       { background: #ffedd5; color: #9a3412; border: 1px solid #fed7aa; }
.bg-critical   { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }

.section-header {
    font-size: 20px; font-weight: 700; color: #0f172a;
    margin: 32px 0 16px 0; padding-bottom: 8px;
    border-bottom: 2px solid #e2e8f0;
}

.perf-table {
    width: 100%; border-collapse: separate; border-spacing: 0;
    border-radius: 10px; overflow: hidden; border: 1px solid #e2e8f0;
}
.perf-table th {
    background: #f1f5f9; color: #475569; padding: 14px 16px;
    font-weight: 600; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px;
}
.perf-table td {
    padding: 12px 16px; border-top: 1px solid #e2e8f0;
    color: #334155; font-size: 14px; background: #ffffff;
}
.perf-table .best-row td { background: #f0fdf4; font-weight: 600; }

.case-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px;
    padding: 24px; margin: 16px 0; line-height: 1.6;
    box-shadow: 0 1px 3px 0 rgba(0,0,0,0.1);
}
.case-card h4 { color: #0284c7; font-size: 18px; margin: 0 0 12px 0; }
</style>
"""

RESOURCE_ICONS = {"DRAM": "💾", "Neon": "💡", "Copper": "🔶", "Lithium": "🔋"}
RESOURCE_COLORS = {"DRAM": "#0284c7", "Neon": "#7c3aed", "Copper": "#d97706", "Lithium": "#059669"}
MODEL_COLORS = {"XGBoost": "#0284c7", "LightGBM": "#059669", "FT-Transformer": "#7c3aed"}

_AXIS_GRID = dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1")
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(255,255,255,1)",
    plot_bgcolor="rgba(255,255,255,1)",
    font=dict(family="Inter, sans-serif", color="#334155"),
    xaxis=dict(**_AXIS_GRID),
    yaxis=dict(**_AXIS_GRID),
    margin=dict(l=40, r=20, t=50, b=40),
    legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#e2e8f0", borderwidth=1, font=dict(size=12, color="#334155")),
)


@st.cache_data(ttl=300)
def load_risk_scores() -> dict:
    path = PROCESSED_DATA_DIR / "risk_scores.csv"
    if path.exists():
        df = pd.read_csv(path)
        return {row["resource"]: float(row["risk_score"]) for _, row in df.iterrows()}
    return {}


@st.cache_data(ttl=300)
def load_metrics() -> pd.DataFrame:
    path = OUTPUTS_DIR / "evaluation_report.csv"
    if path.exists():
        df = pd.read_csv(path)
        df = df.rename(columns={"f1_score": "f1", "train_time_s": "training_time"})
        return df
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_timeline() -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / "risk_timeline.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_labeled_dataset() -> pd.DataFrame:
    path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_global_shap() -> tuple[list[str], np.ndarray]:
    imp_path = OUTPUTS_DIR / "shap" / "feature_importance.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path)
        return imp_df["feature"].tolist(), imp_df["importance"].to_numpy(dtype=float)
    return [], np.array([])


@st.cache_data(ttl=300)
def load_per_sample_shap() -> dict | None:
    npz_path = OUTPUTS_DIR / "shap" / "shap_values.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def risk_color_class(score: float) -> tuple[str, str, str]:
    if score < RISK_THRESHOLDS["low"]:
        return "risk-safe", "bg-safe", "Low Risk"
    if score < RISK_THRESHOLDS["medium"]:
        return "risk-medium", "bg-medium", "Elevated Risk"
    if score < RISK_THRESHOLDS["high"]:
        return "risk-high", "bg-high", "High Risk"
    return "risk-critical", "bg-critical", "Critical"


def risk_hex(score: float) -> str:
    if score < RISK_THRESHOLDS["low"]:
        return "#16a34a"
    if score < RISK_THRESHOLDS["medium"]:
        return "#d97706"
    if score < RISK_THRESHOLDS["high"]:
        return "#ea580c"
    return "#dc2626"


def page_risk_overview() -> None:
    st.markdown(
        f'<h1 style="text-align:center; font-size:36px; font-weight:800; color:#0f172a; margin-bottom:4px;">{DASHBOARD_TITLE}</h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p style="text-align:center; color:#64748b; font-size:16px; margin-bottom:32px;">{DASHBOARD_SUBTITLE}</p>',
        unsafe_allow_html=True,
    )

    scores = load_risk_scores()
    timeline_df = load_timeline()

    if not scores:
        st.warning("No risk scores found. Run `python scripts/train_models.py` first.")
        return

    st.markdown('<div class="section-header">Latest Commodity Risk Scores</div>', unsafe_allow_html=True)
    cols = st.columns(len(RESOURCES))
    for col, res in zip(cols, RESOURCES):
        score = scores.get(res, 0.0)
        color_cls, bg_cls, label = risk_color_class(score)
        icon = RESOURCE_ICONS.get(res, "📦")
        col.markdown(
            f'<div class="metric-card">'
            f'<h3>{icon} {res}</h3>'
            f'<div class="score {color_cls}">{score:.2f}</div>'
            f'<div class="status {bg_cls}">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-header">Weekly Risk Trend Timeline</div>', unsafe_allow_html=True)
    fig = go.Figure()
    if timeline_df.empty:
        st.warning("No risk timeline found. Run `python scripts/run_inference.py`.")
    else:
        for res in RESOURCES:
            res_df = timeline_df[timeline_df["resource"] == res].sort_values("date")
            fig.add_trace(go.Scatter(
                x=res_df["date"],
                y=res_df["risk_score"],
                mode="lines",
                name=res,
                line=dict(color=RESOURCE_COLORS.get(res, "#64748b"), width=2),
                hovertemplate=f"<b>{res}</b><br>Date: %{{x|%Y-%m-%d}}<br>Risk: %{{y:.3f}}<extra></extra>",
            ))

    for name, val in RISK_THRESHOLDS.items():
        fig.add_hline(y=val, line_dash="dot", line_color="#cbd5e1", annotation_text=name.capitalize())

    for i, evt in enumerate(DISRUPTION_EVENTS):
        fig.add_vrect(x0=evt["start"], x1=evt["end"], fillcolor="#fef2f2", line_width=0, layer="below")
        short_desc = evt["description"][:28] + "…" if len(evt["description"]) > 28 else evt["description"]
        fig.add_annotation(
            x=evt["start"],
            y=1.04 if i % 2 == 0 else 0.94,
            text=short_desc,
            showarrow=False,
            xanchor="left",
            font=dict(size=9, color="#ef4444"),
            bgcolor="rgba(255,255,255,0.75)",
        )

    layout_kwargs = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
    fig.update_layout(**layout_kwargs, height=450, title="Weekly Predicted Disruption Risk (XGBoost)", xaxis_title="Date", yaxis_title="Risk Probability", yaxis=dict(range=[0, 1.08], **_AXIS_GRID), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="section-header">Top Global Risk Drivers (Mean |SHAP|)</div>', unsafe_allow_html=True)
    feat_names, importance = load_global_shap()
    if len(importance) == 0:
        st.info("Run `python scripts/train_models.py` to generate SHAP feature importances.")
    else:
        sorted_idx = np.argsort(importance)[::-1][:6]
        driver_cols = st.columns(3)
        max_imp = max(float(importance[sorted_idx[0]]), 1e-6)
        for i, idx in enumerate(sorted_idx):
            feat_display = feat_names[idx].replace("_", " ").title()
            val = float(importance[idx])
            bar_pct = min(val / max_imp * 100.0, 100.0)
            color = "#ef4444" if bar_pct > 70 else "#f59e0b" if bar_pct > 35 else "#10b981"
            with driver_cols[i % 3]:
                st.markdown(
                    f'<div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:16px; margin:8px 0;">'
                    f'<div style="font-weight:600; color:#334155; font-size:14px; margin-bottom:8px;">{feat_display}</div>'
                    f'<div style="background:#f1f5f9; border-radius:6px; height:8px; overflow:hidden;">'
                    f'<div style="width:{bar_pct:.0f}%; height:100%; background:{color}; border-radius:6px;"></div></div>'
                    f'<div style="color:#64748b; font-size:12px; margin-top:6px;">Mean |SHAP|: {val:.3f}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("Pipeline Architecture"):
        st.markdown(
            """
            1. **Market & Macro Ingestion** — Weekly Yahoo Finance series (`HG=F`, `LIT`, `MU`, `LIN`) and CBOE Volatility Index (`^VIX`).
            2. **Trade & Disruption Curation** — Documented Global Trade Alert interventions and historical crisis windows (`2018–2024`).
            3. **Causal Feature Engineering** — Scale-invariant returns, rolling volatility, drawdown, volume spikes, VIX dynamics, and `4`-week lagged disruption history.
            4. **Chronological Benchmarking** — `XGBoost`, `LightGBM`, and PyTorch `FT-Transformer` evaluated on unseen future weeks (`80/20` date cutoff).
            5. **SHAP Attribution** — Real `TreeExplainer` global and per-week local feature explanations.
            """
        )


def page_model_performance() -> None:
    st.markdown('<h2 style="color:#0f172a; font-weight:700;">Model Performance (Chronological Holdout)</h2>', unsafe_allow_html=True)
    metrics_df = load_metrics()
    if metrics_df.empty:
        st.warning("No evaluation report found. Run `python scripts/train_models.py`.")
        return

    best_f1_model = metrics_df.loc[metrics_df["f1"].idxmax(), "model"]
    table_html = '<table class="perf-table"><thead><tr>'
    for col in ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Train Time (s)"]:
        table_html += f"<th>{col}</th>"
    table_html += "</tr></thead><tbody>"

    for _, row in metrics_df.iterrows():
        row_class = ' class="best-row"' if row["model"] == best_f1_model else ""
        prefix = "🏆 " if row["model"] == best_f1_model else ""
        table_html += f"<tr{row_class}><td>{prefix}<strong>{row['model']}</strong></td>"
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
            table_html += f"<td>{float(row.get(metric, 0.0)):.3f}</td>"
        table_html += f"<td>{float(row.get('training_time', 0.0)):.2f}s</td></tr>"
    table_html += "</tbody></table>"
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if (OUTPUTS_DIR / "roc_curves.png").exists():
            st.image(str(OUTPUTS_DIR / "roc_curves.png"), width="stretch")
    with col2:
        if (OUTPUTS_DIR / "pr_curves.png").exists():
            st.image(str(OUTPUTS_DIR / "pr_curves.png"), width="stretch")

    if (OUTPUTS_DIR / "confusion_matrices.png").exists():
        st.image(str(OUTPUTS_DIR / "confusion_matrices.png"), width="stretch")

    fig_time = go.Figure()
    for _, row in metrics_df.iterrows():
        mname = row["model"]
        t_val = float(row.get("training_time", 0.0))
        fig_time.add_trace(go.Bar(
            x=[mname], y=[t_val],
            marker_color=MODEL_COLORS.get(mname, "#64748b"),
            text=f"{t_val:.2f}s", textposition="outside", showlegend=False,
        ))
    fig_time.update_layout(**PLOTLY_LAYOUT, height=340, title="Training Wall-Clock Time", yaxis_title="Seconds")
    st.plotly_chart(fig_time, width="stretch")


def page_explainability() -> None:
    st.markdown('<h2 style="color:#0f172a; font-weight:700;">Model Explainability (Real TreeExplainer SHAP)</h2>', unsafe_allow_html=True)

    feat_names, importance = load_global_shap()
    if len(importance) == 0:
        st.warning("No global SHAP data found. Run `python scripts/train_models.py`.")
        return

    order = np.argsort(importance)
    fig_imp = go.Figure(go.Bar(
        x=importance[order],
        y=[feat_names[i].replace("_", " ").title() for i in order],
        orientation="h",
        marker_color="#0284c7",
        text=[f"{importance[i]:.3f}" for i in order],
        textposition="outside",
    ))
    fig_imp.update_layout(**PLOTLY_LAYOUT, height=max(420, len(feat_names) * 28), title="Global Mean |SHAP Value| (Test Set)", xaxis_title="Mean |SHAP Value|")
    st.plotly_chart(fig_imp, width="stretch")

    shap_bar = OUTPUTS_DIR / "shap" / "bar_plot.png"
    shap_summary = OUTPUTS_DIR / "shap" / "summary_plot.png"
    if shap_bar.exists() or shap_summary.exists():
        cols = st.columns(2)
        if shap_bar.exists():
            cols[0].image(str(shap_bar), caption="SHAP Feature Importance", width="stretch")
        if shap_summary.exists():
            cols[1].image(str(shap_summary), caption="SHAP Beeswarm Summary", width="stretch")

    st.markdown('<div class="section-header">Per-Prediction SHAP Attribution</div>', unsafe_allow_html=True)
    shap_bundle = load_per_sample_shap()
    if shap_bundle is None:
        st.warning("Per-sample SHAP matrix missing. Run `python scripts/run_inference.py`.")
        return

    resources_arr = shap_bundle["resources"].astype(str)
    dates_arr = shap_bundle["dates"].astype(str)
    sv_all = shap_bundle["shap_values"]
    scores_arr = shap_bundle["risk_scores"]
    labels_arr = shap_bundle["risk_labels"]
    fnames = shap_bundle["feature_names"].astype(str).tolist()
    x_vals = shap_bundle["X_values"]

    c1, c2 = st.columns(2)
    with c1:
        sel_res = st.selectbox("Select Resource", RESOURCES)
    res_indices = np.where(resources_arr == sel_res)[0]
    res_dates = dates_arr[res_indices].tolist()
    with c2:
        sel_date = st.selectbox("Select Week", res_dates, index=len(res_dates) - 1)

    row_pos = int(res_indices[res_dates.index(sel_date)])
    sv_row = sv_all[row_pos]
    pred_score = float(scores_arr[row_pos])
    true_lbl = int(labels_arr[row_pos])
    label_txt = "Disruption (1)" if true_lbl == 1 else "Normal (0)" if true_lbl == 0 else "N/A"

    st.info(f"**{sel_res} ({sel_date})** — Predicted Risk Probability: **{pred_score:.3f}** | Ground Truth Label: **{label_txt}**")

    top_k = min(10, len(fnames))
    top_idx = np.argsort(np.abs(sv_row))[::-1][:top_k]
    wf_feats = [fnames[i].replace("_", " ").title() for i in top_idx][::-1]
    wf_vals = [float(sv_row[i]) for i in top_idx][::-1]
    wf_xvals = [float(x_vals[row_pos, i]) for i in top_idx][::-1]
    colors_wf = ["#ef4444" if v > 0 else "#10b981" for v in wf_vals]

    fig_wf = go.Figure(go.Bar(
        x=wf_vals,
        y=[f"{name} ({val:.2f})" for name, val in zip(wf_feats, wf_xvals)],
        orientation="h",
        marker_color=colors_wf,
        text=[f"{v:+.3f}" for v in wf_vals],
        textposition="outside",
    ))
    fig_wf.update_layout(**PLOTLY_LAYOUT, height=400, title=f"Exact TreeExplainer SHAP Breakdown — {sel_res} @ {sel_date}", xaxis_title="SHAP Log-Odds Contribution")
    fig_wf.add_vline(x=0, line_color="#94a3b8", line_width=1)
    st.plotly_chart(fig_wf, width="stretch")


def page_case_studies() -> None:
    st.markdown('<h2 style="color:#0f172a; font-weight:700;">Historical Crisis Case Studies</h2>', unsafe_allow_html=True)

    labeled_df = load_labeled_dataset()
    timeline_df = load_timeline()

    event_labels = [f"{evt['start']} | {evt['description']}" for evt in DISRUPTION_EVENTS]
    choice = st.selectbox("Select Documented Event", event_labels, index=min(4, len(event_labels) - 1))
    evt = DISRUPTION_EVENTS[event_labels.index(choice)]

    st.markdown(
        f'<div class="case-card">'
        f'<h4>{evt["description"]}</h4>'
        f'<p><strong>Period:</strong> {evt["start"]} to {evt["end"]} &nbsp;|&nbsp; '
        f'<strong>Severity:</strong> {evt["severity"]:.2f} &nbsp;|&nbsp; '
        f'<strong>Affected Resources:</strong> {", ".join(evt["resources"])}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not timeline_df.empty:
        fig = go.Figure()
        for res in evt["resources"]:
            rdf = timeline_df[timeline_df["resource"] == res].sort_values("date")
            fig.add_trace(go.Scatter(
                x=rdf["date"], y=rdf["risk_score"], mode="lines",
                name=res, line=dict(color=RESOURCE_COLORS.get(res, "#64748b"), width=2.3),
            ))
        fig.add_vrect(x0=evt["start"], x1=evt["end"], fillcolor="rgba(239,68,68,0.12)", line=dict(color="#ef4444", dash="dash"))
        layout_kwargs = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
        fig.update_layout(**layout_kwargs, height=400, title=f"Predicted Risk Timeline — {evt['description']}", xaxis_title="Date", yaxis_title="Risk Probability", yaxis=dict(range=[0, 1.05], **_AXIS_GRID))
        st.plotly_chart(fig, width="stretch")

    if not labeled_df.empty:
        st.markdown('<div class="section-header">Observed Dataset Indicators During Window</div>', unsafe_allow_html=True)
        win = labeled_df[
            (labeled_df["date"] >= evt["start"])
            & (labeled_df["date"] <= evt["end"])
            & (labeled_df["resource"].isin(evt["resources"]))
        ]
        if not win.empty:
            rows = []
            for res in evt["resources"]:
                rw = win[win["resource"] == res].sort_values("date")
                if rw.empty:
                    continue
                p_start = float(rw["price"].iloc[0])
                p_end = float(rw["price"].iloc[-1])
                pct_chg = ((p_end - p_start) / p_start * 100.0) if p_start else 0.0
                peak_vol = float(rw["price_volatility_12w"].max())
                peak_vix = float(rw["vix_close"].max())
                trade_wks = int(rw["trade_restriction_active"].sum())
                peak_pred = 0.0
                if not timeline_df.empty:
                    tw = timeline_df[(timeline_df["resource"] == res) & (timeline_df["date"] >= evt["start"]) & (timeline_df["date"] <= evt["end"])]
                    if not tw.empty:
                        peak_pred = float(tw["risk_score"].max())
                rows.append({
                    "Resource": res,
                    "Weeks": len(rw),
                    "Price Change (%)": round(pct_chg, 2),
                    "Peak 12w Volatility (%)": round(peak_vol, 2),
                    "Peak VIX": round(peak_vix, 2),
                    "Trade Alert Weeks": trade_wks,
                    "Peak Predicted Risk": round(peak_pred, 3),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            '<div style="text-align:center; padding:16px 0;">'
            '<div style="font-size:36px;">🔗</div>'
            '<div style="font-size:16px; font-weight:700; color:#0f172a;">Supply Chain Risk</div>'
            '<div style="font-size:11px; color:#64748b; letter-spacing:1px;">EARLY-WARNING ENGINE</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        page = st.radio(
            "Navigation",
            ["🎯 Risk Overview", "📊 Model Performance", "🔍 Explainability", "📚 Case Studies"],
            label_visibility="collapsed",
        )
        st.markdown("---")

        scores = load_risk_scores()
        st.markdown('<div style="font-size:12px; color:#64748b; font-weight:600; text-transform:uppercase; margin-bottom:10px;">Latest Risk Status</div>', unsafe_allow_html=True)
        for res in RESOURCES:
            score = scores.get(res, 0.0)
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid #e2e8f0;">'
                f'<span style="color:#334155; font-size:13px;">{RESOURCE_ICONS.get(res, "📦")} {res}</span>'
                f'<span style="color:{risk_hex(score)}; font-weight:700; font-size:14px;">{score:.2f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        for label, path, fname in [
            ("Labeled Dataset (CSV)", PROCESSED_DATA_DIR / "labeled_dataset.csv", "labeled_dataset.csv"),
            ("Evaluation Report (CSV)", OUTPUTS_DIR / "evaluation_report.csv", "evaluation_report.csv"),
        ]:
            if path.exists():
                st.download_button(label, data=path.read_bytes(), file_name=fname, mime="text/csv", width="stretch")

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
