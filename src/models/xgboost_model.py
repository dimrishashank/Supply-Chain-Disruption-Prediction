"""
XGBoost Model — Supply Chain Risk Classification
==================================================
Gradient-boosted tree classifier tuned for binary supply-chain
disruption prediction.  Handles class imbalance automatically
via ``scale_pos_weight`` computed from the label distribution.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
from xgboost import XGBClassifier

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import XGBOOST_PARAMS, RANDOM_STATE, MODELS_DIR

logger = logging.getLogger(__name__)


class XGBoostModel:
    """XGBoost wrapper for supply-chain risk prediction.

    Parameters
    ----------
    params : dict, optional
        Hyperparameters forwarded to ``XGBClassifier``.
        Falls back to ``config.settings.XGBOOST_PARAMS``.
    """

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or XGBOOST_PARAMS.copy()
        self.model: Optional[XGBClassifier] = None
        self.feature_names: list[str] = []

    # ── Training ────────────────────────────────────────────────
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "XGBoostModel":
        """Train the XGBoost classifier.

        Automatically computes ``scale_pos_weight`` from the class
        ratio (negative / positive) to handle imbalanced labels.

        Parameters
        ----------
        X_train : np.ndarray
            Training features of shape ``(n_samples, n_features)``.
        y_train : np.ndarray
            Binary labels ``{0, 1}`` of shape ``(n_samples,)``.

        Returns
        -------
        XGBoostModel
            Self, for fluent chaining.
        """
        try:
            # Store feature names if DataFrame-like
            if hasattr(X_train, "columns"):
                self.feature_names = list(X_train.columns)

            # Compute class imbalance ratio
            n_negative = int(np.sum(y_train == 0))
            n_positive = int(np.sum(y_train == 1))
            scale_pos_weight = n_negative / max(n_positive, 1)

            params = self.params.copy()
            params["scale_pos_weight"] = scale_pos_weight

            logger.info(
                "Training XGBoost — %d samples, scale_pos_weight=%.2f",
                len(y_train),
                scale_pos_weight,
            )

            self.model = XGBClassifier(**params)
            self.model.fit(X_train, y_train)

            logger.info("XGBoost training complete.")
            return self

        except Exception as exc:
            logger.error("XGBoost training failed: %s", exc)
            raise

    # ── Inference ───────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class predictions ``{0, 1}``."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class **1** (disruption)."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        probas = self.model.predict_proba(X)
        return probas[:, 1]

    # ── Introspection ──────────────────────────────────────────
    def get_feature_importance(self) -> Dict[str, float]:
        """Return ``{feature_name: importance}`` dict.

        Uses *gain*-based importance from the underlying booster.
        Falls back to generic ``f0, f1, …`` names when column
        names are unavailable.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        importances = self.model.feature_importances_
        names = (
            self.feature_names
            if self.feature_names
            else [f"f{i}" for i in range(len(importances))]
        )
        return dict(zip(names, importances.tolist()))

    # ── Persistence ────────────────────────────────────────────
    def save(self, path: Optional[str | Path] = None) -> Path:
        """Serialise the trained model to disk via joblib.

        Parameters
        ----------
        path : str or Path, optional
            Destination file.  Defaults to ``models/xgboost_model.pkl``.

        Returns
        -------
        Path
            Absolute path to the saved artefact.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        path = Path(path) if path else MODELS_DIR / "xgboost_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": self.feature_names}, path)
        logger.info("XGBoost model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "XGBoostModel":
        """Deserialise a previously saved model.

        Parameters
        ----------
        path : str or Path, optional
            Source file.  Defaults to ``models/xgboost_model.pkl``.

        Returns
        -------
        XGBoostModel
            Loaded instance ready for inference.
        """
        path = Path(path) if path else MODELS_DIR / "xgboost_model.pkl"
        data = joblib.load(path)

        instance = cls()
        instance.model = data["model"]
        instance.feature_names = data.get("feature_names", [])
        logger.info("XGBoost model loaded ← %s", path)
        return instance
