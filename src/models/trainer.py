"""
Model Trainer — Orchestrates training for all models
======================================================
Loads the labelled dataset, performs a chronological train/test split,
trains XGBoost, FT-Transformer, and TabPFN, and collects timing and
prediction artefacts for downstream evaluation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TEST_SPLIT_RATIO,
)
from src.models.xgboost_model import XGBoostModel
from src.models.ft_transformer import FTTransformerModel
from src.models.tabpfn_model import TabPFNModel

logger = logging.getLogger(__name__)

# Columns to exclude from features (non-numeric / metadata / leaky variables)
_NON_FEATURE_COLS = {"date", "resource", "risk_label", "unit", "country", "disruption_active"}


class ModelTrainer:
    """End-to-end model training pipeline.

    Parameters
    ----------
    labeled_dataset_path : str or Path, optional
        Path to the labelled CSV.  Defaults to
        ``data/processed/labeled_dataset.csv``.
    """

    def __init__(self, labeled_dataset_path: Optional[str | Path] = None) -> None:
        self.dataset_path = (
            Path(labeled_dataset_path)
            if labeled_dataset_path
            else PROCESSED_DATA_DIR / "labeled_dataset.csv"
        )

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Labelled dataset not found: {self.dataset_path}"
            )

        logger.info("Loading labelled dataset from %s", self.dataset_path)
        self.df: pd.DataFrame = pd.read_csv(self.dataset_path)
        logger.info("  → %d rows, %d columns", *self.df.shape)

        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.feature_names: List[str] = []
        self._results: Dict = {}

    # ── Data preparation ────────────────────────────────────────
    def prepare_data(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Prepare chronological train / test split.

        * Sort rows by ``date`` (time-based, **not** random).
        * Split at the 80 % mark.
        * Drop non-feature columns (``date``, ``resource``, ``risk_label``).

        Returns
        -------
        tuple
            ``(X_train, X_test, y_train, y_test)``
        """
        df = self.df.copy()

        # Ensure date column is datetime-like and sorted
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)

        # Chronological split
        split_idx = int(len(df) * (1 - TEST_SPLIT_RATIO))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        # Separate labels
        y_train = train_df["risk_label"].values.astype(int)
        y_test = test_df["risk_label"].values.astype(int)

        # Drop non-feature columns
        drop_cols = [c for c in _NON_FEATURE_COLS if c in train_df.columns]
        X_train = train_df.drop(columns=drop_cols)
        X_test = test_df.drop(columns=drop_cols)

        # Safety net: drop any remaining non-numeric columns
        str_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
        if str_cols:
            logger.warning("Dropping non-numeric columns: %s", str_cols)
            X_train = X_train.drop(columns=str_cols)
            X_test = X_test.drop(columns=str_cols)

        # Store feature names
        self.feature_names = list(X_train.columns)

        # Handle any remaining NaN values
        X_train = X_train.fillna(0)
        X_test = X_test.fillna(0)

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        logger.info(
            "Data prepared — train=%d, test=%d, features=%d",
            len(X_train), len(X_test), len(self.feature_names),
        )
        logger.info(
            "  Label distribution — train: %.1f%% positive, test: %.1f%% positive",
            100 * y_train.mean(), 100 * y_test.mean(),
        )

        return X_train, X_test, y_train, y_test

    # ── Training ────────────────────────────────────────────────
    def train_all_models(self) -> Dict:
        """Train XGBoost, FT-Transformer, and TabPFN.

        Measures wall-clock training time for each model, collects
        predictions and probabilities on the test set, saves model
        artefacts to the ``models/`` directory, and returns a results
        dictionary.

        Returns
        -------
        dict
            ``{model_name: {model, predictions, probabilities, train_time}}``
        """
        if self.X_train is None:
            self.prepare_data()

        results: Dict = {}

        # ── 1. XGBoost ──────────────────────────────────────────
        print("\n" + "=" * 60)
        print("  Training XGBoost …")
        print("=" * 60)
        try:
            xgb = XGBoostModel()
            t0 = time.time()
            xgb.fit(self.X_train, self.y_train)
            train_time = time.time() - t0

            preds = xgb.predict(self.X_test)
            probs = xgb.predict_proba(self.X_test)
            xgb.save()

            results["XGBoost"] = {
                "model": xgb,
                "predictions": preds,
                "probabilities": probs,
                "train_time": train_time,
            }
            print(f"  ✓ XGBoost trained in {train_time:.2f}s")
        except Exception as exc:
            logger.error("XGBoost training failed: %s", exc)
            print(f"  ✗ XGBoost failed: {exc}")

        # ── 2. FT-Transformer ──────────────────────────────────
        print("\n" + "=" * 60)
        print("  Training FT-Transformer …")
        print("=" * 60)
        try:
            ft = FTTransformerModel()
            t0 = time.time()
            ft.fit(self.X_train, self.y_train)
            train_time = time.time() - t0

            preds = ft.predict(self.X_test)
            probs = ft.predict_proba(self.X_test)
            ft.save()

            results["FT-Transformer"] = {
                "model": ft,
                "predictions": preds,
                "probabilities": probs,
                "train_time": train_time,
            }
            print(f"  ✓ FT-Transformer trained in {train_time:.2f}s")
        except Exception as exc:
            logger.error("FT-Transformer training failed: %s", exc)
            print(f"  ✗ FT-Transformer failed: {exc}")

        # ── 3. TabPFN ──────────────────────────────────────────
        print("\n" + "=" * 60)
        print("  Training TabPFN …")
        print("=" * 60)
        try:
            tab = TabPFNModel()
            t0 = time.time()
            tab.fit(self.X_train, self.y_train)
            train_time = time.time() - t0

            preds = tab.predict(self.X_test)
            probs = tab.predict_proba(self.X_test)
            tab.save()

            results["TabPFN"] = {
                "model": tab,
                "predictions": preds,
                "probabilities": probs,
                "train_time": train_time,
            }
            print(f"  ✓ TabPFN trained in {train_time:.2f}s")
        except Exception as exc:
            logger.error("TabPFN training failed: %s", exc)
            print(f"  ✗ TabPFN failed: {exc}")

        # ── Summary ────────────────────────────────────────────
        print("\n" + "=" * 60)
        print(f"  Training complete — {len(results)}/{3} models succeeded")
        print("=" * 60)

        self._results = results
        return results

    # ── Accessors ──────────────────────────────────────────────
    def get_results(self) -> Dict:
        """Return the latest training results dictionary."""
        return self._results
