"""
Supply Chain Disruption Prediction — Model Training & Evaluation Pipeline
=========================================================================
End-to-end training pipeline:
  1. Ensure labeled dataset exists (or build via data pipeline)
  2. Train XGBoost, LightGBM, and FT-Transformer on chronological splits
  3. Generate evaluation report CSV + ROC / PR / Confusion Matrix plots
  4. Generate global & per-sample SHAP attributions + inference timeline

Usage:
    python scripts/train_models.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR
from src.labels.label_generator import build_labeled_dataset
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.explainability.shap_explainer import ShapExplainer
from scripts.run_inference import run_inference


def run_pipeline() -> None:
    print("\n[Step 1/4] Preparing Labeled Dataset")
    print("-" * 50)
    labeled_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    if not labeled_path.exists():
        build_labeled_dataset()

    print("\n[Step 2/4] Model Training (Chronological 80/20 Split)")
    print("-" * 50)
    trainer = ModelTrainer(labeled_dataset_path=str(labeled_path))
    trainer.prepare_data()
    print(f"  Train: {len(trainer.X_train)} rows | Test: {len(trainer.X_test)} rows | Features: {len(trainer.feature_names)}")
    results = trainer.train_all_models()

    print("\n[Step 3/4] Model Evaluation & Visualisation")
    print("-" * 50)
    evaluator = ModelEvaluator()
    evaluator.generate_report(results, trainer.y_test)

    print("\n[Step 4/4] SHAP Explainability & Inference Export")
    print("-" * 50)
    explainer = ShapExplainer()
    xgb_wrapper = results["XGBoost"]["model"]
    shap_values = explainer.explain_xgboost(
        xgb_wrapper.model,
        trainer.X_test,
        trainer.feature_names,
    )

    shap_dir = OUTPUTS_DIR / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    explainer.plot_summary(
        shap_values,
        trainer.X_test,
        trainer.feature_names,
        str(shap_dir / "summary_plot.png"),
    )
    explainer.plot_bar(
        shap_values,
        str(shap_dir / "bar_plot.png"),
        feature_names=trainer.feature_names,
    )
    run_inference()


if __name__ == "__main__":
    print("=" * 60)
    print("  Supply Chain Disruption Prediction — Training Pipeline")
    print("=" * 60)
    t0 = time.time()
    run_pipeline()
    print(f"\nTotal pipeline time: {time.time() - t0:.1f}s")
    print("=" * 60)
