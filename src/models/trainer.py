"""
Model Trainer — Orchestrates training for all benchmark architectures
=====================================================================
Loads labeled_dataset.csv, applies a strict date-based chronological
80/20 train/test split across all commodities, trains XGBoost,
LightGBM, and FT-Transformer, and exports trained artifacts.
"""

from __future__ import annotations

import sys
import os
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import PROCESSED_DATA_DIR, TEST_SPLIT_RATIO
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.ft_transformer import FTTransformerModel

logger = logging.getLogger(__name__)

# Exclude metadata, targets, current-week ground truth, and raw non-stationary level cols
_NON_FEATURE_COLS = {
    "date",
    "resource",
    "risk_label",
    "unit",
    "country",
    "disruption_active",
    "event_severity",
    "price",
    "volume",
    "price_ma_4w",
    "price_ma_12w",
}


class ModelTrainer:
    """End-to-end model training pipeline with strict chronological cutoff."""

    def __init__(self, labeled_dataset_path: Optional[str | Path] = None) -> None:
        self.dataset_path = (
            Path(labeled_dataset_path)
            if labeled_dataset_path
            else PROCESSED_DATA_DIR / "labeled_dataset.csv"
        )
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Labelled dataset not found: {self.dataset_path}")

        self.df: pd.DataFrame = pd.read_csv(self.dataset_path, parse_dates=["date"])
        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.feature_names: List[str] = []
        self._results: Dict = {}

    def prepare_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Split chronologically by date across all resources (first 80% vs last 20%)."""
        df = self.df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["date", "resource"]).reset_index(drop=True)

        unique_dates = np.sort(df["date"].unique())
        cutoff_idx = max(1, int(len(unique_dates) * (1.0 - TEST_SPLIT_RATIO))) - 1
        cutoff_date = pd.Timestamp(unique_dates[cutoff_idx])

        train_df = df[df["date"] <= cutoff_date].reset_index(drop=True)
        test_df = df[df["date"] > cutoff_date].reset_index(drop=True)

        self.train_df = train_df
        self.test_df = test_df

        y_train = train_df["risk_label"].values.astype(int)
        y_test = test_df["risk_label"].values.astype(int)

        drop_cols = [c for c in _NON_FEATURE_COLS if c in train_df.columns]
        X_train = train_df.drop(columns=drop_cols)
        X_test = test_df.drop(columns=drop_cols)

        str_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
        if str_cols:
            X_train = X_train.drop(columns=str_cols)
            X_test = X_test.drop(columns=str_cols)

        X_train = X_train.fillna(0.0)
        X_test = X_test.fillna(0.0)

        self.feature_names = list(X_train.columns)
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        return X_train, X_test, y_train, y_test

    def train_all_models(self) -> Dict:
        if self.X_train is None:
            self.prepare_data()

        results: Dict = {}
        model_specs = [
            ("XGBoost", XGBoostModel),
            ("LightGBM", LightGBMModel),
            ("FT-Transformer", FTTransformerModel),
        ]

        for name, cls in model_specs:
            print(f"\nTraining {name}...")
            model = cls()
            t0 = time.time()
            model.fit(self.X_train, self.y_train)
            train_time = time.time() - t0

            preds = model.predict(self.X_test)
            probs = model.predict_proba(self.X_test)
            model.save()

            results[name] = {
                "model": model,
                "predictions": preds,
                "probabilities": probs,
                "train_time": train_time,
            }
            print(f"  {name} finished in {train_time:.2f}s (threshold={getattr(model, 'threshold', 0.5):.2f})")

        self._results = results
        return results

    def get_results(self) -> Dict:
        return self._results
