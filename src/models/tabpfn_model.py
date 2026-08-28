"""
TabPFN Model — Supply Chain Risk Classification
=================================================
Prior-fitted network for small-to-medium tabular datasets.
Automatically subsamples rows (>3 000) and selects top-variance
features (>100) to satisfy TabPFN constraints.

Falls back to ``sklearn.ensemble.GradientBoostingClassifier``
when the ``tabpfn`` package is not installed.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import RANDOM_STATE, MODELS_DIR

logger = logging.getLogger(__name__)

# ── Attempt to import TabPFN ───────────────────────────────────
_HAS_TABPFN = False
try:
    from tabpfn import TabPFNClassifier

    _HAS_TABPFN = True
except ImportError:
    warnings.warn(
        "tabpfn is not installed. "
        "TabPFNModel will fall back to sklearn GradientBoostingClassifier.",
        stacklevel=2,
    )

_MAX_ROWS = 3_000
_MAX_FEATURES = 100


class TabPFNModel:
    """TabPFN wrapper for supply-chain risk prediction.

    Handles TabPFN's input constraints by:
    * **Sub-sampling** training rows to 3 000 (stratified) when needed.
    * **Feature selection** — keeping the top 100 features by variance.

    If ``tabpfn`` is missing, transparently swaps in a
    ``GradientBoostingClassifier`` with sensible defaults.
    """

    def __init__(self) -> None:
        self.model = None
        self.feature_names: list[str] = []
        self._using_fallback: bool = not _HAS_TABPFN
        self._selected_feature_idx: Optional[np.ndarray] = None

    # ── Internal helpers ────────────────────────────────────────
    @staticmethod
    def _stratified_subsample(
        X: np.ndarray, y: np.ndarray, max_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a stratified sub-sample capped at *max_rows*."""
        from sklearn.model_selection import train_test_split

        _, X_sub, _, y_sub = train_test_split(
            X, y,
            test_size=max_rows / len(y),
            stratify=y,
            random_state=RANDOM_STATE,
        )
        return X_sub, y_sub

    def _select_top_features(
        self, X: np.ndarray, max_features: int
    ) -> np.ndarray:
        """Select top *max_features* columns by variance."""
        variances = np.var(X, axis=0)
        idx = np.argsort(variances)[::-1][:max_features]
        self._selected_feature_idx = np.sort(idx)
        return X[:, self._selected_feature_idx]

    def _apply_feature_selection(self, X: np.ndarray) -> np.ndarray:
        """Apply stored feature selection mask to new data."""
        if self._selected_feature_idx is not None:
            return X[:, self._selected_feature_idx]
        return X

    # ── Training ────────────────────────────────────────────────
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "TabPFNModel":
        """Train TabPFN (or fallback) with automatic constraint handling.

        Parameters
        ----------
        X_train : np.ndarray
            Training features ``(n_samples, n_features)``.
        y_train : np.ndarray
            Binary labels ``{0, 1}``.

        Returns
        -------
        TabPFNModel
            Self.
        """
        try:
            if hasattr(X_train, "columns"):
                self.feature_names = list(X_train.columns)

            X_train = np.asarray(X_train, dtype=np.float64)
            y_train = np.asarray(y_train, dtype=np.int64)

            # Feature constraint
            if X_train.shape[1] > _MAX_FEATURES:
                logger.info(
                    "TabPFN: reducing features %d → %d by variance",
                    X_train.shape[1], _MAX_FEATURES,
                )
                X_train = self._select_top_features(X_train, _MAX_FEATURES)

            # Row constraint
            if X_train.shape[0] > _MAX_ROWS:
                logger.info(
                    "TabPFN: sub-sampling %d → %d rows (stratified)",
                    X_train.shape[0], _MAX_ROWS,
                )
                X_train, y_train = self._stratified_subsample(
                    X_train, y_train, _MAX_ROWS
                )

            # ---- Fallback path -----------------------------------------
            if self._using_fallback:
                from sklearn.ensemble import GradientBoostingClassifier

                logger.warning(
                    "Using GradientBoostingClassifier fallback for TabPFN."
                )
                self.model = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                )
                self.model.fit(X_train, y_train)
                logger.info("GradientBoosting fallback training complete.")
                return self

            # ---- Native TabPFN path ------------------------------------
            logger.info(
                "Training TabPFN — %d samples, %d features",
                X_train.shape[0], X_train.shape[1],
            )
            try:
                try:
                    # TabPFN v2+ API
                    self.model = TabPFNClassifier(device="cpu")
                except TypeError:
                    try:
                        # Older TabPFN API
                        self.model = TabPFNClassifier(device="cpu", N_ensemble_configurations=32)
                    except TypeError:
                        self.model = TabPFNClassifier()
                self.model.fit(X_train, y_train)
                logger.info("TabPFN training complete.")
                return self
            except Exception as tabpfn_exc:
                # License issues, download errors, etc. — fall back
                logger.warning(
                    "TabPFN native failed (%s), switching to GradientBoosting fallback.",
                    tabpfn_exc,
                )
                print(f"  TabPFN native failed, using GradientBoostingClassifier fallback.")
                self._using_fallback = True
                from sklearn.ensemble import GradientBoostingClassifier
                self.model = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                )
                self.model.fit(X_train, y_train)
                logger.info("GradientBoosting fallback training complete.")
                return self

        except Exception as exc:
            logger.error("TabPFN training failed: %s", exc)
            raise

    # ── Inference ───────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class predictions ``{0, 1}``."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        X = np.asarray(X, dtype=np.float64)
        X = self._apply_feature_selection(X)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class **1** (disruption)."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        X = np.asarray(X, dtype=np.float64)
        X = self._apply_feature_selection(X)
        probas = self.model.predict_proba(X)
        return probas[:, 1]

    # ── Persistence ────────────────────────────────────────────
    def save(self, path: Optional[str | Path] = None) -> Path:
        """Serialise model to disk via joblib.

        Parameters
        ----------
        path : str or Path, optional
            Defaults to ``models/tabpfn_model.pkl``.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        path = Path(path) if path else MODELS_DIR / "tabpfn_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "feature_names": self.feature_names,
                "using_fallback": self._using_fallback,
                "selected_feature_idx": self._selected_feature_idx,
            },
            path,
        )
        logger.info("TabPFN model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "TabPFNModel":
        """Deserialise a previously saved model.

        Parameters
        ----------
        path : str or Path, optional
            Defaults to ``models/tabpfn_model.pkl``.
        """
        path = Path(path) if path else MODELS_DIR / "tabpfn_model.pkl"
        data = joblib.load(path)

        instance = cls()
        instance.model = data["model"]
        instance.feature_names = data.get("feature_names", [])
        instance._using_fallback = data.get("using_fallback", not _HAS_TABPFN)
        instance._selected_feature_idx = data.get("selected_feature_idx")
        logger.info("TabPFN model loaded ← %s", path)
        return instance
