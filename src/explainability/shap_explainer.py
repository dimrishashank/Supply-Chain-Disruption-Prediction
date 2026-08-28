"""
SHAP Explainer — Model-agnostic and tree-specific explanations
================================================================
Provides SHAP-based feature-attribution explanations for trained
models.  Generates summary, waterfall, and bar plots, and produces
human-readable risk narratives for individual predictions.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import OUTPUTS_DIR

logger = logging.getLogger(__name__)

# ── Dark-theme styling ─────────────────────────────────────────
_DARK_BG = "#0f1117"
_CARD_BG = "#1a1d29"
_TEXT_COLOR = "#e0e0e8"
_GRID_COLOR = "#2a2d3a"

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

# SHAP output directory
SHAP_DIR = OUTPUTS_DIR / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)


class ShapExplainer:
    """SHAP-based model explainability for supply-chain risk models.

    Supports tree-specific ``TreeExplainer`` for XGBoost and
    model-agnostic ``KernelExplainer`` for any ``predict_proba``
    callable.
    """

    # ── Tree-specific explanation (XGBoost) ─────────────────────
    def explain_xgboost(
        self,
        model,
        X_test: np.ndarray,
        feature_names: List[str],
    ) -> np.ndarray:
        """Compute SHAP values for an XGBoost model using TreeExplainer.

        Parameters
        ----------
        model : XGBoostModel
            Trained XGBoost wrapper.  The underlying ``model.model``
            (an ``XGBClassifier``) is passed to ``shap.TreeExplainer``.
        X_test : np.ndarray
            Test features ``(n_samples, n_features)``.
        feature_names : list[str]
            Human-readable feature names.

        Returns
        -------
        np.ndarray
            SHAP values of shape ``(n_samples, n_features)``.
        """
        try:
            import shap

            # Extract underlying XGBClassifier
            xgb_model = model.model if hasattr(model, "model") else model
            explainer = shap.TreeExplainer(xgb_model)
            shap_values = explainer.shap_values(X_test)

            # For binary classification, shap_values may be a list
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Class 1 (disruption)

            logger.info(
                "TreeExplainer SHAP values computed — shape %s",
                shap_values.shape,
            )
            return shap_values

        except Exception as exc:
            logger.error("SHAP TreeExplainer failed: %s", exc)
            raise

    # ── Generic / model-agnostic explanation ────────────────────
    def explain_generic(
        self,
        model_predict_fn: Callable,
        X_test: np.ndarray,
        feature_names: List[str],
        background_samples: int = 50,
    ) -> np.ndarray:
        """Compute SHAP values using KernelExplainer (model-agnostic).

        A small background sample is drawn from *X_test* to keep
        runtime manageable.

        Parameters
        ----------
        model_predict_fn : callable
            Function mapping ``X → probabilities`` (class 1).
        X_test : np.ndarray
            Test features ``(n_samples, n_features)``.
        feature_names : list[str]
            Feature names.
        background_samples : int
            Number of background samples for KernelExplainer.

        Returns
        -------
        np.ndarray
            SHAP values ``(n_samples, n_features)``.
        """
        try:
            import shap

            X_test = np.asarray(X_test, dtype=np.float64)

            # Background sample
            n_bg = min(background_samples, len(X_test))
            bg_idx = np.random.RandomState(42).choice(
                len(X_test), size=n_bg, replace=False
            )
            background = X_test[bg_idx]

            explainer = shap.KernelExplainer(model_predict_fn, background)

            # Compute on a subset to stay fast
            n_explain = min(200, len(X_test))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shap_values = explainer.shap_values(X_test[:n_explain])

            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            logger.info(
                "KernelExplainer SHAP values computed — shape %s",
                shap_values.shape,
            )
            return shap_values

        except Exception as exc:
            logger.error("SHAP KernelExplainer failed: %s", exc)
            raise

    # ── Summary / beeswarm plot ─────────────────────────────────
    def plot_summary(
        self,
        shap_values: np.ndarray,
        X_test: np.ndarray,
        feature_names: List[str],
        save_path: Optional[str | Path] = None,
    ) -> Path:
        """Generate SHAP beeswarm / summary plot.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values ``(n_samples, n_features)``.
        X_test : np.ndarray
            Test features (used to colour dots by feature value).
        feature_names : list[str]
            Feature names for y-axis labels.
        save_path : str or Path, optional
            Defaults to ``outputs/shap/summary_plot.png``.

        Returns
        -------
        Path
            Path to saved figure.
        """
        try:
            import shap

            save_path = (
                Path(save_path) if save_path else SHAP_DIR / "summary_plot.png"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # Align rows
            n = min(len(shap_values), len(X_test))
            sv = shap_values[:n]
            xt = np.asarray(X_test)[:n]

            import pandas as pd
            X_df = pd.DataFrame(xt, columns=feature_names[:xt.shape[1]])

            fig = plt.figure(figsize=(10, max(6, len(feature_names) * 0.35)))
            shap.summary_plot(
                sv, X_df, feature_names=feature_names[:xt.shape[1]],
                show=False, plot_size=None,
            )
            plt.title("SHAP Feature Importance — Summary",
                       fontsize=14, fontweight="bold", color=_TEXT_COLOR)
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=_DARK_BG)
            plt.close(fig)

            logger.info("SHAP summary plot saved → %s", save_path)
            return save_path

        except Exception as exc:
            logger.error("SHAP summary plot failed: %s", exc)
            raise

    # ── Waterfall plot (single prediction) ──────────────────────
    def plot_waterfall(
        self,
        shap_values: np.ndarray,
        index: int,
        save_path: Optional[str | Path] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Path:
        """Generate a SHAP waterfall plot for a single prediction.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values ``(n_samples, n_features)``.
        index : int
            Row index of the prediction to explain.
        save_path : str or Path, optional
            Defaults to ``outputs/shap/waterfall_{index}.png``.
        feature_names : list[str], optional
            Feature names for labelling.

        Returns
        -------
        Path
            Path to saved figure.
        """
        try:
            import shap

            save_path = (
                Path(save_path) if save_path
                else SHAP_DIR / f"waterfall_{index}.png"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            sv_row = shap_values[index]
            base_value = 0.0  # Approximate baseline

            explanation = shap.Explanation(
                values=sv_row,
                base_values=base_value,
                feature_names=feature_names,
            )

            fig = plt.figure(figsize=(10, max(6, len(sv_row) * 0.3)))
            shap.plots.waterfall(explanation, show=False)
            plt.title(f"SHAP Waterfall — Sample {index}",
                       fontsize=14, fontweight="bold", color=_TEXT_COLOR)
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches="tight",
                        facecolor=_DARK_BG)
            plt.close(fig)

            logger.info("SHAP waterfall plot saved → %s", save_path)
            return save_path

        except Exception as exc:
            logger.error("SHAP waterfall plot failed: %s", exc)
            raise

    # ── Bar plot (mean |SHAP|) ──────────────────────────────────
    def plot_bar(
        self,
        shap_values: np.ndarray,
        save_path: Optional[str | Path] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Path:
        """Generate a mean |SHAP| bar plot.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values ``(n_samples, n_features)``.
        save_path : str or Path, optional
            Defaults to ``outputs/shap/bar_plot.png``.
        feature_names : list[str], optional
            Feature names.

        Returns
        -------
        Path
            Path to saved figure.
        """
        try:
            save_path = (
                Path(save_path) if save_path else SHAP_DIR / "bar_plot.png"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)

            mean_abs = np.mean(np.abs(shap_values), axis=0)
            n_features = len(mean_abs)
            names = (
                feature_names[:n_features]
                if feature_names
                else [f"f{i}" for i in range(n_features)]
            )
            
            import pandas as pd
            pd.DataFrame({"feature": names, "importance": mean_abs}).to_csv(
                SHAP_DIR / "feature_importance.csv", index=False
            )

            # Sort descending
            order = np.argsort(mean_abs)[::-1]
            top_n = min(20, n_features)  # Show top 20
            order = order[:top_n]

            fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.35)))
            bars = ax.barh(
                range(top_n), mean_abs[order][::-1],
                color="#00d4aa", edgecolor="#0f1117", linewidth=0.5,
            )
            ax.set_yticks(range(top_n))
            ax.set_yticklabels([names[i] for i in order][::-1])
            ax.set_xlabel("Mean |SHAP Value|")
            ax.set_title("Feature Importance — Mean |SHAP|",
                          fontsize=14, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            logger.info("SHAP bar plot saved → %s", save_path)
            return save_path

        except Exception as exc:
            logger.error("SHAP bar plot failed: %s", exc)
            raise

    # ── Top risk drivers ────────────────────────────────────────
    def get_top_drivers(
        self,
        shap_values: np.ndarray,
        index: int,
        feature_names: List[str],
        n: int = 5,
    ) -> List[Tuple[str, float]]:
        """Return the top *n* risk-driving features for a single prediction.

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values ``(n_samples, n_features)``.
        index : int
            Row index.
        feature_names : list[str]
            Feature names.
        n : int
            Number of top drivers to return.

        Returns
        -------
        list[tuple[str, float]]
            ``[(feature_name, contribution_pct), …]`` sorted descending.
        """
        try:
            sv = shap_values[index]
            abs_sv = np.abs(sv)
            total = abs_sv.sum()

            if total == 0:
                return [(feature_names[i], 0.0) for i in range(min(n, len(sv)))]

            contributions = abs_sv / total * 100
            top_idx = np.argsort(contributions)[::-1][:n]

            drivers = [
                (feature_names[i], round(float(contributions[i]), 1))
                for i in top_idx
            ]
            return drivers

        except Exception as exc:
            logger.error("get_top_drivers failed: %s", exc)
            return []

    # ── Human-readable explanation ──────────────────────────────
    def generate_risk_explanation(
        self,
        shap_values: np.ndarray,
        index: int,
        feature_names: List[str],
    ) -> str:
        """Generate a human-readable risk explanation string.

        Produces output like::

            Price Increased (+22%) → Negative News (+31%) → Export Ban (+27%)

        Parameters
        ----------
        shap_values : np.ndarray
            SHAP values ``(n_samples, n_features)``.
        index : int
            Row index.
        feature_names : list[str]
            Feature names.

        Returns
        -------
        str
            Human-readable chain of risk drivers.
        """
        try:
            drivers = self.get_top_drivers(shap_values, index, feature_names, n=5)

            if not drivers:
                return "No significant risk drivers identified."

            # Determine direction of each driver
            sv = shap_values[index]
            parts: List[str] = []
            for feat_name, pct in drivers:
                feat_idx = feature_names.index(feat_name)
                direction = "↑" if sv[feat_idx] > 0 else "↓"

                # Clean up feature name for readability
                display_name = (
                    feat_name
                    .replace("_", " ")
                    .title()
                )
                parts.append(f"{display_name} {direction} ({pct:.0f}%)")

            explanation = " → ".join(parts)
            logger.info("Risk explanation (sample %d): %s", index, explanation)
            return explanation

        except Exception as exc:
            logger.error("generate_risk_explanation failed: %s", exc)
            return "Unable to generate explanation."
