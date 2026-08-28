"""
Model Evaluator — Metrics, comparison tables, and visualisations
=================================================================
Computes classification metrics for each trained model, produces
ROC / PR / confusion-matrix plots with a clean dark theme, and
exports a consolidated evaluation report CSV.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import OUTPUTS_DIR

logger = logging.getLogger(__name__)

# ── Global plot styling (dark theme) ─────────────────────────
_DARK_BG = "#0f1117"
_CARD_BG = "#1a1d29"
_TEXT_COLOR = "#e0e0e8"
_GRID_COLOR = "#2a2d3a"
_PALETTE = ["#00d4aa", "#7c4dff", "#ff6b6b", "#ffd93d", "#4fc3f7"]

plt.rcParams.update({
    "figure.facecolor": _DARK_BG,
    "axes.facecolor": _CARD_BG,
    "axes.edgecolor": _GRID_COLOR,
    "axes.labelcolor": _TEXT_COLOR,
    "text.color": _TEXT_COLOR,
    "xtick.color": _TEXT_COLOR,
    "ytick.color": _TEXT_COLOR,
    "grid.color": _GRID_COLOR,
    "grid.alpha": 0.3,
    "legend.facecolor": _CARD_BG,
    "legend.edgecolor": _GRID_COLOR,
    "font.family": "sans-serif",
    "font.size": 11,
})


class ModelEvaluator:
    """Evaluate and compare binary classification models.

    All generated plots and reports are saved under the project's
    ``outputs/`` directory.
    """

    # ── Single-model evaluation ─────────────────────────────────
    def evaluate_model(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        model_name: str,
    ) -> Dict[str, float]:
        """Compute classification metrics for a single model.

        Parameters
        ----------
        y_true : np.ndarray
            Ground-truth labels ``{0, 1}``.
        y_pred : np.ndarray
            Hard predictions.
        y_proba : np.ndarray
            Predicted probabilities for class 1.
        model_name : str
            Human-readable model identifier.

        Returns
        -------
        dict
            ``{metric_name: value}``
        """
        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_proba),
            "pr_auc": average_precision_score(y_true, y_proba),
        }
        logger.info(
            "%s — F1=%.3f  ROC-AUC=%.3f  PR-AUC=%.3f",
            model_name, metrics["f1_score"], metrics["roc_auc"], metrics["pr_auc"],
        )
        return metrics

    # ── Multi-model comparison ──────────────────────────────────
    def compare_models(
        self, results: Dict, y_test: np.ndarray
    ) -> pd.DataFrame:
        """Build a comparison DataFrame across all trained models.

        Parameters
        ----------
        results : dict
            Output of ``ModelTrainer.train_all_models()``.
        y_test : np.ndarray
            Ground-truth test labels.

        Returns
        -------
        pd.DataFrame
            One row per model, sorted by F1 descending.
        """
        rows: List[Dict] = []
        for name, data in results.items():
            m = self.evaluate_model(
                y_test, data["predictions"], data["probabilities"], name
            )
            m["train_time_s"] = data.get("train_time", 0.0)
            rows.append(m)

        df = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
        df = df.reset_index(drop=True)

        print("\n" + "=" * 70)
        print("  MODEL COMPARISON")
        print("=" * 70)
        print(df.to_string(index=False, float_format="%.4f"))
        return df

    # ── ROC curves ──────────────────────────────────────────────
    def plot_roc_curves(
        self,
        results: Dict,
        y_test: np.ndarray,
        save_path: Optional[str | Path] = None,
    ) -> Path:
        """Overlay ROC curves for all models and save as PNG.

        Parameters
        ----------
        results : dict
            Training results dict.
        y_test : np.ndarray
            Ground-truth labels.
        save_path : str or Path, optional
            Defaults to ``outputs/roc_curves.png``.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        save_path = Path(save_path) if save_path else OUTPUTS_DIR / "roc_curves.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 6))

        for idx, (name, data) in enumerate(results.items()):
            fpr, tpr, _ = roc_curve(y_test, data["probabilities"])
            auc = roc_auc_score(y_test, data["probabilities"])
            ax.plot(fpr, tpr, color=_PALETTE[idx % len(_PALETTE)],
                    linewidth=2.2, label=f"{name}  (AUC = {auc:.3f})")

        ax.plot([0, 1], [0, 1], "--", color="#555", linewidth=1, alpha=0.6)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("ROC curves saved → %s", save_path)
        return save_path

    # ── PR curves ───────────────────────────────────────────────
    def plot_pr_curves(
        self,
        results: Dict,
        y_test: np.ndarray,
        save_path: Optional[str | Path] = None,
    ) -> Path:
        """Overlay Precision-Recall curves for all models.

        Parameters
        ----------
        results : dict
            Training results dict.
        y_test : np.ndarray
            Ground-truth labels.
        save_path : str or Path, optional
            Defaults to ``outputs/pr_curves.png``.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        save_path = Path(save_path) if save_path else OUTPUTS_DIR / "pr_curves.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 6))

        for idx, (name, data) in enumerate(results.items()):
            prec, rec, _ = precision_recall_curve(y_test, data["probabilities"])
            ap = average_precision_score(y_test, data["probabilities"])
            ax.plot(rec, prec, color=_PALETTE[idx % len(_PALETTE)],
                    linewidth=2.2, label=f"{name}  (AP = {ap:.3f})")

        # Baseline = prevalence
        baseline = y_test.mean()
        ax.axhline(baseline, ls="--", color="#555", linewidth=1, alpha=0.6,
                    label=f"Baseline ({baseline:.2f})")

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curves — Model Comparison",
                      fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("PR curves saved → %s", save_path)
        return save_path

    # ── Confusion matrices ──────────────────────────────────────
    def plot_confusion_matrices(
        self,
        results: Dict,
        y_test: np.ndarray,
        save_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot side-by-side confusion matrices for all models.

        Parameters
        ----------
        results : dict
            Training results dict.
        y_test : np.ndarray
            Ground-truth labels.
        save_path : str or Path, optional
            Defaults to ``outputs/confusion_matrices.png``.

        Returns
        -------
        Path
            Path to the saved figure.
        """
        save_path = (
            Path(save_path) if save_path else OUTPUTS_DIR / "confusion_matrices.png"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))

        if n_models == 1:
            axes = [axes]

        for ax, (name, data) in zip(axes, results.items()):
            cm = confusion_matrix(y_test, data["predictions"])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="viridis", ax=ax,
                xticklabels=["No Risk", "Risk"],
                yticklabels=["No Risk", "Risk"],
                linewidths=0.5, linecolor=_GRID_COLOR,
                cbar_kws={"shrink": 0.8},
            )
            ax.set_title(name, fontsize=13, fontweight="bold")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")

        fig.suptitle(
            "Confusion Matrices — Model Comparison",
            fontsize=15, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("Confusion matrices saved → %s", save_path)
        return save_path

    # ── Full report ─────────────────────────────────────────────
    def generate_report(
        self,
        results: Dict,
        y_test: np.ndarray,
        save_path: Optional[str | Path] = None,
    ) -> Path:
        """Generate and save a full evaluation report.

        Produces:
        * ``outputs/evaluation_report.csv`` — metrics table.
        * ``outputs/roc_curves.png``
        * ``outputs/pr_curves.png``
        * ``outputs/confusion_matrices.png``

        Parameters
        ----------
        results : dict
            Training results dict.
        y_test : np.ndarray
            Ground-truth labels.
        save_path : str or Path, optional
            CSV destination.  Defaults to ``outputs/evaluation_report.csv``.

        Returns
        -------
        Path
            Path to the CSV report.
        """
        save_path = (
            Path(save_path) if save_path else OUTPUTS_DIR / "evaluation_report.csv"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Comparison table
        df = self.compare_models(results, y_test)
        df.to_csv(save_path, index=False)
        logger.info("Evaluation report saved → %s", save_path)

        # Generate all plots
        self.plot_roc_curves(results, y_test)
        self.plot_pr_curves(results, y_test)
        self.plot_confusion_matrices(results, y_test)

        print(f"\n  📊 Full evaluation report saved → {save_path}")
        return save_path
