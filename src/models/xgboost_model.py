"""
XGBoost Model — Supply Chain Disruption Classification
======================================================
Gradient-boosted tree classifier with class-imbalance weighting and
validation-calibrated decision threshold (no test leakage).
"""

from __future__ import annotations

import sys
import os
import logging
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import XGBOOST_PARAMS, MODELS_DIR

logger = logging.getLogger(__name__)


def _calibrate_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on validation probabilities."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.20, 0.80, 25):
        score = f1_score(y_true, (y_proba >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


class XGBoostModel:
    """XGBoost wrapper for supply-chain disruption classification."""

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or XGBOOST_PARAMS.copy()
        self.model: Optional[XGBClassifier] = None
        self.feature_names: list[str] = []
        self.threshold: float = 0.5

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "XGBoostModel":
        if hasattr(X_train, "columns"):
            self.feature_names = list(X_train.columns)

        X_arr = np.asarray(X_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=int)

        # Tune decision threshold on chronological validation tail (last 20% of train)
        val_cut = max(1, int(len(X_arr) * 0.8))
        if val_cut < len(X_arr) and len(np.unique(y_arr[:val_cut])) == 2 and len(np.unique(y_arr[val_cut:])) == 2:
            n_neg_sub = int(np.sum(y_arr[:val_cut] == 0))
            n_pos_sub = int(np.sum(y_arr[:val_cut] == 1))
            sub_params = self.params.copy()
            sub_params["scale_pos_weight"] = n_neg_sub / max(n_pos_sub, 1)
            sub_model = XGBClassifier(**sub_params)
            sub_model.fit(X_arr[:val_cut], y_arr[:val_cut])
            val_proba = sub_model.predict_proba(X_arr[val_cut:])[:, 1]
            self.threshold = _calibrate_threshold(y_arr[val_cut:], val_proba)
        else:
            self.threshold = 0.5

        n_neg = int(np.sum(y_arr == 0))
        n_pos = int(np.sum(y_arr == 1))
        full_params = self.params.copy()
        full_params["scale_pos_weight"] = n_neg / max(n_pos, 1)

        self.model = XGBClassifier(**full_params)
        self.model.fit(X_arr, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        X_arr = np.asarray(X, dtype=np.float32)
        return self.model.predict_proba(X_arr)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        importances = self.model.feature_importances_
        names = self.feature_names or [f"f{i}" for i in range(len(importances))]
        return dict(zip(names, importances.tolist()))

    def save(self, path: Optional[str | Path] = None) -> Path:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        path = Path(path) if path else MODELS_DIR / "xgboost_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names, "threshold": self.threshold},
            path,
        )
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "XGBoostModel":
        path = Path(path) if path else MODELS_DIR / "xgboost_model.pkl"
        data = joblib.load(path)
        inst = cls()
        inst.model = data["model"]
        inst.feature_names = data.get("feature_names", [])
        inst.threshold = float(data.get("threshold", 0.5))
        return inst
