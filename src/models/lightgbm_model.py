"""
LightGBM Model — Supply Chain Disruption Classification
=======================================================
Leaf-wise gradient-boosted decision tree classifier using native
LightGBM with balanced class weighting and validation threshold calibration.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import LIGHTGBM_PARAMS, MODELS_DIR


def _calibrate_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.20, 0.80, 25):
        score = f1_score(y_true, (y_proba >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


class LightGBMModel:
    """LightGBM classifier wrapper for supply-chain disruption prediction."""

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or LIGHTGBM_PARAMS.copy()
        self.model: Optional[LGBMClassifier] = None
        self.feature_names: list[str] = []
        self.threshold: float = 0.5

    def _to_frame(self, X: np.ndarray | pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if self.feature_names:
                return X[self.feature_names].astype(np.float32)
            return X.astype(np.float32)
        cols = self.feature_names if self.feature_names else [f"f{i}" for i in range(X.shape[1])]
        return pd.DataFrame(np.asarray(X, dtype=np.float32), columns=cols)

    def fit(self, X_train: np.ndarray | pd.DataFrame, y_train: np.ndarray) -> "LightGBMModel":
        if hasattr(X_train, "columns"):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [f"f{i}" for i in range(X_train.shape[1])]

        X_df = self._to_frame(X_train)
        y_arr = np.asarray(y_train, dtype=int)

        val_cut = max(1, int(len(X_df) * 0.8))
        if val_cut < len(X_df) and len(np.unique(y_arr[:val_cut])) == 2 and len(np.unique(y_arr[val_cut:])) == 2:
            sub_model = LGBMClassifier(**self.params)
            sub_model.fit(X_df.iloc[:val_cut], y_arr[:val_cut])
            val_proba = sub_model.predict_proba(X_df.iloc[val_cut:])[:, 1]
            self.threshold = _calibrate_threshold(y_arr[val_cut:], val_proba)
        else:
            self.threshold = 0.5

        self.model = LGBMClassifier(**self.params)
        self.model.fit(X_df, y_arr)
        return self

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        X_df = self._to_frame(X)
        return self.model.predict_proba(X_df)[:, 1]

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def save(self, path: Optional[str | Path] = None) -> Path:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        path = Path(path) if path else MODELS_DIR / "lightgbm_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "feature_names": self.feature_names, "threshold": self.threshold},
            path,
        )
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "LightGBMModel":
        path = Path(path) if path else MODELS_DIR / "lightgbm_model.pkl"
        data = joblib.load(path)
        inst = cls()
        inst.model = data["model"]
        inst.feature_names = data.get("feature_names", [])
        inst.threshold = float(data.get("threshold", 0.5))
        return inst
