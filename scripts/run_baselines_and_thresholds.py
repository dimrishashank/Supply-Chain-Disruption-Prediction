"""Reproducible Classical Baselines, Threshold Trade-off & Zero-SHAP Diagnostic.

Runs on the exact same chronological 80/20 split used by ModelTrainer without
modifying existing trained models or evaluation_report.csv.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DATA_DIR
from src.models.trainer import ModelTrainer
from src.models.xgboost_model import XGBoostModel


def main() -> None:
    trainer = ModelTrainer()
    X_tr, X_te, y_tr, y_te = trainer.prepare_data()

    # 1) Feature diagnostics (explain why any feature has 0.0 SHAP)
    df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_dataset.csv")
    print("=== FEATURE VARIANCE DIAGNOSTIC (policy_shock_active & trade flags) ===")
    for col in ("trade_restriction_active", "export_restriction_active", "policy_shock_active"):
        nz_all = int((df[col] != 0).sum()) if col in df.columns else -1
        nz_tr = int((X_tr[col] != 0).sum()) if col in X_tr.columns else -1
        nz_te = int((X_te[col] != 0).sum()) if col in X_te.columns else -1
        print(f"  {col}: nonzero_all={nz_all}/{len(df)}, train={nz_tr}/{len(X_tr)}, test={nz_te}/{len(X_te)}")

    # 2) Classical baselines on identical chronological hold-out split
    rows = []
    for name, clf in [
        ("Dummy (most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))),
    ]:
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1]
        roc = float(roc_auc_score(y_te, y_prob)) if len(np.unique(y_prob)) > 1 else 0.5
        pr = float(average_precision_score(y_te, y_prob))
        rows.append({
            "model": name,
            "accuracy": round(float(accuracy_score(y_te, y_pred)), 4),
            "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr, 4),
        })

    # Append saved benchmark models for side-by-side comparison
    ev = pd.read_csv(OUTPUTS_DIR / "evaluation_report.csv")
    for _, r in ev.iterrows():
        rows.append({
            "model": r["model"],
            "accuracy": round(float(r["accuracy"]), 4),
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "f1_score": round(float(r["f1_score"]), 4),
            "roc_auc": round(float(r["roc_auc"]), 4),
            "pr_auc": round(float(r["pr_auc"]), 4),
        })

    comp = pd.DataFrame(rows)
    out_csv = OUTPUTS_DIR / "baseline_comparison.csv"
    comp.to_csv(out_csv, index=False)
    print("\n=== BASELINE COMPARISON (SAME 264-ROW CHRONO TEST SPLIT) ===")
    print(comp.to_string(index=False))

    # 3) XGBoost Precision-Recall threshold sweep
    xgb_model = XGBoostModel.load(MODELS_DIR / "xgboost_model.pkl")
    probs = xgb_model.predict_proba(X_te)
    print(f"\nSaved XGBoost default threshold: {getattr(xgb_model, 'threshold', 'N/A')}")
    sweep_rows = []
    for thr in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]:
        pred = (probs >= thr).astype(int)
        sweep_rows.append({
            "threshold": thr,
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_te, pred, zero_division=0)), 4),
            "flagged_weeks": int(pred.sum()),
        })
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_csv = OUTPUTS_DIR / "xgb_threshold_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)
    print("\n=== XGBOOST THRESHOLD SWEEP ===")
    print(sweep_df.to_string(index=False))
    print(f"\nSaved: {out_csv} and {sweep_csv}")


if __name__ == "__main__":
    main()
