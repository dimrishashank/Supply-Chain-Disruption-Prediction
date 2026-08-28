"""
Supply Chain Risk Intelligence Framework - Model Training Pipeline
==================================================================
End-to-end training pipeline:
  1. Build labeled dataset (features + binary labels)
  2. Train XGBoost, FT-Transformer, and TabPFN
  3. Evaluate all models and generate comparison plots
  4. Generate SHAP explanations for the best model

Usage:
    python scripts/train_models.py
"""

import sys
import os
import time
import traceback

# Ensure project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR


def run_pipeline():
    """Execute the full training and evaluation pipeline."""

    # ── Step 1: Build Labeled Dataset ──────────────────────────
    print("\n  Step 1/4 - Building Labeled Dataset")
    print("-" * 50)

    labeled_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    if not labeled_path.exists():
        print("  Labeled dataset not found. Building from scratch...")
        try:
            from src.labels.label_generator import build_labeled_dataset
            labeled_df = build_labeled_dataset()
        except Exception as e:
            print(f"  Failed to build labeled dataset: {e}")
            traceback.print_exc()
            return
    else:
        import pandas as pd
        labeled_df = pd.read_csv(labeled_path, parse_dates=["date"])
        print(f"  Loaded existing labeled dataset: {labeled_df.shape}")

    pos = int(labeled_df["risk_label"].sum())
    total = len(labeled_df)
    print(f"  Label distribution: Risk=1 -> {pos} ({100*pos/total:.1f}%), "
          f"Risk=0 -> {total-pos} ({100*(total-pos)/total:.1f}%)")

    # ── Step 2: Train Models ───────────────────────────────────
    print("\n  Step 2/4 - Model Training")
    print("-" * 50)

    try:
        from src.models.trainer import ModelTrainer

        trainer = ModelTrainer(labeled_dataset_path=str(labeled_path))
        trainer.prepare_data()
        results = trainer.train_all_models()

        print(f"\n  Trained {len(results)} models successfully.")
    except Exception as e:
        print(f"  Model training failed: {e}")
        traceback.print_exc()
        return

    # ── Step 3: Evaluation ─────────────────────────────────────
    print("\n  Step 3/4 - Model Evaluation")
    print("-" * 50)

    try:
        from src.models.evaluator import ModelEvaluator

        evaluator = ModelEvaluator()

        # Build comparison table
        comparison = evaluator.compare_models(results, trainer.y_test)

        print("\n  Model Comparison:")
        print("  " + "=" * 65)
        print(f"  {'Model':<20} {'Accuracy':>8} {'F1':>8} {'ROC-AUC':>8} {'PR-AUC':>8}")
        print("  " + "-" * 65)
        for _, row in comparison.iterrows():
            print(
                f"  {row['model']:<20} "
                f"{row.get('accuracy', 0):>8.4f} "
                f"{row.get('f1_score', 0):>8.4f} "
                f"{row.get('roc_auc', 0):>8.4f} "
                f"{row.get('pr_auc', 0):>8.4f}"
            )
        print("  " + "=" * 65)

        # Best model
        best_col = 'f1_score' if 'f1_score' in comparison.columns else 'f1'
        best = comparison.sort_values(best_col, ascending=False).iloc[0]
        print(f"\n  Best model: {best['model']} (F1={best[best_col]:.4f})")

        # Generate plots
        try:
            evaluator.plot_roc_curves(results, trainer.y_test)
            evaluator.plot_pr_curves(results, trainer.y_test)
            evaluator.plot_confusion_matrices(results, trainer.y_test)
            evaluator.generate_report(results, trainer.y_test)
            print("  Evaluation plots saved to outputs/")
        except Exception as e:
            print(f"  Warning: Plot generation failed: {e}")

    except Exception as e:
        print(f"  Evaluation failed: {e}")
        traceback.print_exc()

    # ── Step 4: SHAP Explainability ────────────────────────────
    print("\n  Step 4/4 - SHAP Explainability")
    print("-" * 50)

    try:
        from src.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer()

        # Explain XGBoost (best supported by SHAP)
        if "XGBoost" in results:
            xgb_model = results["XGBoost"]["model"]
            print("  Generating SHAP explanations for XGBoost...")
            shap_values = explainer.explain_xgboost(
                xgb_model.model if hasattr(xgb_model, 'model') else xgb_model,
                trainer.X_test,
                trainer.feature_names,
            )

            shap_dir = OUTPUTS_DIR / "shap"
            shap_dir.mkdir(parents=True, exist_ok=True)

            explainer.plot_summary(shap_values, trainer.X_test, trainer.feature_names,
                                   str(shap_dir / "summary_plot.png"))
            explainer.plot_bar(shap_values, str(shap_dir / "bar_plot.png"))

            # Generate explanation for a sample high-risk prediction
            try:
                explanation = explainer.generate_risk_explanation(
                    shap_values, 0, trainer.feature_names
                )
                print(f"  Sample explanation: {explanation}")
            except Exception:
                pass

            print("  SHAP explanations saved to outputs/shap/")
        else:
            print("  Skipping SHAP (XGBoost not available)")

    except Exception as e:
        print(f"  SHAP explainability failed: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 60)
    print("  Supply Chain Risk Intelligence Framework")
    print("  Model Training Pipeline")
    print("=" * 60)

    t_start = time.time()
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
    except Exception as e:
        print(f"\nPipeline failed with unexpected error: {e}")
        traceback.print_exc()

    elapsed_total = time.time() - t_start
    print(f"\nTotal pipeline time: {elapsed_total:.1f}s")
    print("=" * 60)
