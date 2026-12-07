"""
Supply Chain Disruption Prediction — Inference & Per-Sample SHAP Runner
=====================================================================
Loads the trained XGBoost model, computes risk probabilities across
labeled_dataset.csv, exports risk_timeline.csv & risk_scores.csv,
and saves per-sample TreeExplainer SHAP values for the dashboard.

Usage:
    python scripts/run_inference.py
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR
from src.models.xgboost_model import XGBoostModel


def run_inference() -> None:
    print("Running inference and computing per-sample SHAP attributions...")

    labeled_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    feature_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
    dataset_path = labeled_path if labeled_path.exists() else feature_path
    model_path = MODELS_DIR / "xgboost_model.pkl"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run scripts/generate_data.py first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run scripts/train_models.py first.")

    df = pd.read_csv(dataset_path, parse_dates=["date"]).sort_values(["date", "resource"]).reset_index(drop=True)
    xgb_wrapper = XGBoostModel.load(model_path)
    feature_cols = xgb_wrapper.feature_names
    if not feature_cols:
        raise ValueError("Loaded XGBoost model does not store feature_names.")

    X = df[feature_cols].fillna(0.0).astype(np.float32)
    risk_scores = np.clip(xgb_wrapper.predict_proba(X), 0.0, 1.0)
    df["risk_score"] = risk_scores

    # 1. Save full timeline & latest scores
    timeline_df = df[["date", "resource", "risk_score"]].copy()
    timeline_path = PROCESSED_DATA_DIR / "risk_timeline.csv"
    timeline_df.to_csv(timeline_path, index=False)

    latest_df = timeline_df.sort_values("date").groupby("resource", as_index=False).last()
    scores_path = PROCESSED_DATA_DIR / "risk_scores.csv"
    latest_df[["resource", "risk_score"]].to_csv(scores_path, index=False)

    # 2. Save real per-sample TreeExplainer SHAP values for interactive dashboard inspection
    explainer = shap.TreeExplainer(xgb_wrapper.model)
    shap_vals = explainer.shap_values(X)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.ravel(base_val)[-1])
    else:
        base_val = float(base_val)

    shap_dir = OUTPUTS_DIR / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    shap_npz = shap_dir / "shap_values.npz"
    np.savez_compressed(
        shap_npz,
        shap_values=np.asarray(shap_vals, dtype=np.float32),
        base_value=np.array([base_val], dtype=np.float32),
        feature_names=np.array(feature_cols, dtype=str),
        dates=np.array(df["date"].dt.strftime("%Y-%m-%d").tolist(), dtype=str),
        resources=np.array(df["resource"].tolist(), dtype=str),
        risk_scores=risk_scores.astype(np.float32),
        risk_labels=(df["risk_label"].to_numpy(dtype=np.int32) if "risk_label" in df.columns else np.full(len(df), -1, dtype=np.int32)),
        X_values=X.to_numpy(dtype=np.float32),
    )

    print(f"Saved {len(timeline_df)} predictions -> {timeline_path.name}, {scores_path.name}")
    print(f"Saved real per-sample SHAP matrix {shap_vals.shape} -> {shap_npz.name}")


if __name__ == "__main__":
    run_inference()
