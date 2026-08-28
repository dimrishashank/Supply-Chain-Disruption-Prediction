"""
FT-Transformer Model — Supply Chain Risk Classification
=========================================================
Attention-based tabular model using Feature Tokeniser + Transformer.
Falls back to ``sklearn.neural_network.MLPClassifier`` when
``tab_transformer_pytorch`` is not installed.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import FT_TRANSFORMER_PARAMS, RANDOM_STATE, MODELS_DIR

logger = logging.getLogger(__name__)

# ── Attempt to import tab_transformer_pytorch ──────────────────
_HAS_TAB_TRANSFORMER = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from tab_transformer_pytorch import FTTransformer

    _HAS_TAB_TRANSFORMER = True
except ImportError:
    warnings.warn(
        "tab_transformer_pytorch is not installed. "
        "FTTransformerModel will fall back to sklearn MLPClassifier.",
        stacklevel=2,
    )


# ====================================================================
# Fallback: sklearn MLPClassifier wrapper
# ====================================================================
class _MLPFallback:
    """Drop-in stand-in used when PyTorch / tab_transformer is absent."""

    def __init__(self, params: Dict) -> None:
        from sklearn.neural_network import MLPClassifier

        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=params.get("epochs", 50),
            learning_rate_init=params.get("learning_rate", 1e-3),
            random_state=RANDOM_STATE,
            early_stopping=True,
            validation_fraction=0.1,
            verbose=False,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]


# ====================================================================
# Main class
# ====================================================================
class FTTransformerModel:
    """FT-Transformer for binary supply-chain risk prediction.

    Parameters
    ----------
    params : dict, optional
        Hyperparameters.  Falls back to ``config.settings.FT_TRANSFORMER_PARAMS``.
    """

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or FT_TRANSFORMER_PARAMS.copy()
        self.model = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: list[str] = []
        self._using_fallback: bool = False

    # ── Training ────────────────────────────────────────────────
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "FTTransformerModel":
        """Train the FT-Transformer (or MLP fallback).

        The training loop:
        1. Normalise features with ``StandardScaler``.
        2. Hold out 10 % of training data for early stopping.
        3. Build ``FTTransformer`` from ``tab_transformer_pytorch``.
        4. Optimise with ``BCEWithLogitsLoss`` + Adam.
        5. Early-stop when validation loss has not improved for 5 epochs.

        Parameters
        ----------
        X_train : np.ndarray
            Training features ``(n_samples, n_features)``.
        y_train : np.ndarray
            Binary labels ``{0, 1}``.

        Returns
        -------
        FTTransformerModel
            Self, for fluent chaining.
        """
        try:
            if hasattr(X_train, "columns"):
                self.feature_names = list(X_train.columns)

            X_train = np.asarray(X_train, dtype=np.float32)
            y_train = np.asarray(y_train, dtype=np.float32)

            # ---- Fallback path ------------------------------------------
            if not _HAS_TAB_TRANSFORMER:
                logger.warning("Using MLPClassifier fallback for FT-Transformer.")
                self._using_fallback = True
                self.model = _MLPFallback(self.params)
                self.model.fit(X_train, y_train.astype(int))
                return self

            # ---- PyTorch path -------------------------------------------
            self._using_fallback = False
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_train).astype(np.float32)

            # Validation split (last 10 %)
            n_val = max(1, int(len(X_scaled) * 0.1))
            X_val, y_val = X_scaled[-n_val:], y_train[-n_val:]
            X_tr, y_tr = X_scaled[:-n_val], y_train[:-n_val]

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            n_features = X_tr.shape[1]
            p = self.params

            model = FTTransformer(
                categories=(),
                num_continuous=n_features,
                dim=p.get("dim", 32),
                depth=p.get("depth", 4),
                heads=p.get("heads", 4),
                dim_out=1,
                attn_dropout=p.get("attn_dropout", 0.1),
                ff_dropout=p.get("ff_dropout", 0.1),
            ).to(device)

            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=p.get("learning_rate", 1e-3)
            )

            batch_size = p.get("batch_size", 64)
            epochs = p.get("epochs", 50)

            # Tensors
            t_X_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
            t_y_tr = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(1)
            t_X_val = torch.tensor(X_val, dtype=torch.float32, device=device)
            t_y_val = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)

            train_ds = TensorDataset(t_X_tr, t_y_tr)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

            # Training loop with early stopping
            best_val_loss = float("inf")
            patience, patience_counter = 5, 0
            best_state = None

            logger.info(
                "Training FT-Transformer — %d samples, %d features, device=%s",
                len(X_tr), n_features, device,
            )

            for epoch in range(1, epochs + 1):
                model.train()
                epoch_loss = 0.0
                for xb, yb in train_loader:
                    # FTTransformer expects (categ, continuous) — no categoricals
                    logits = model(torch.empty(xb.size(0), 0, dtype=torch.long, device=device), xb)
                    loss = criterion(logits, yb)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * xb.size(0)

                # Validation
                model.eval()
                with torch.no_grad():
                    val_logits = model(
                        torch.empty(t_X_val.size(0), 0, dtype=torch.long, device=device),
                        t_X_val,
                    )
                    val_loss = criterion(val_logits, t_y_val).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                if epoch % 10 == 0 or epoch == 1:
                    logger.info(
                        "  Epoch %3d/%d — train_loss=%.4f  val_loss=%.4f",
                        epoch, epochs, epoch_loss / len(X_tr), val_loss,
                    )

                if patience_counter >= patience:
                    logger.info("  Early stopping at epoch %d", epoch)
                    break

            # Restore best weights
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            self.model = model.cpu()

            logger.info("FT-Transformer training complete.")
            return self

        except Exception as exc:
            logger.error("FT-Transformer training failed: %s", exc)
            raise

    # ── Inference ───────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class predictions ``{0, 1}``."""
        proba = self.predict_proba(X)
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of class **1** (disruption)."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        try:
            if self._using_fallback:
                return self.model.predict_proba(X)

            X = np.asarray(X, dtype=np.float32)
            X_scaled = self.scaler.transform(X).astype(np.float32)

            device = torch.device("cpu")
            t_X = torch.tensor(X_scaled, dtype=torch.float32, device=device)

            self.model.eval()
            with torch.no_grad():
                logits = self.model(
                    torch.empty(t_X.size(0), 0, dtype=torch.long, device=device),
                    t_X,
                )
            return torch.sigmoid(logits).squeeze(-1).numpy()

        except Exception as exc:
            logger.error("FT-Transformer prediction failed: %s", exc)
            raise

    # ── Persistence ────────────────────────────────────────────
    def save(self, path: Optional[str | Path] = None) -> Path:
        """Serialise model + scaler to disk.

        Parameters
        ----------
        path : str or Path, optional
            Defaults to ``models/ft_transformer_model.pkl``.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        path = Path(path) if path else MODELS_DIR / "ft_transformer_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "using_fallback": self._using_fallback,
            "feature_names": self.feature_names,
            "params": self.params,
        }

        if self._using_fallback:
            payload["model"] = self.model
        else:
            payload["scaler"] = self.scaler
            payload["state_dict"] = self.model.state_dict()
            payload["n_features"] = (
                self.scaler.n_features_in_ if self.scaler else None
            )

        joblib.dump(payload, path)
        logger.info("FT-Transformer model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "FTTransformerModel":
        """Deserialise a previously saved model.

        Parameters
        ----------
        path : str or Path, optional
            Defaults to ``models/ft_transformer_model.pkl``.
        """
        path = Path(path) if path else MODELS_DIR / "ft_transformer_model.pkl"
        payload = joblib.load(path)

        instance = cls(params=payload.get("params"))
        instance.feature_names = payload.get("feature_names", [])
        instance._using_fallback = payload.get("using_fallback", False)

        if instance._using_fallback:
            instance.model = payload["model"]
        else:
            if not _HAS_TAB_TRANSFORMER:
                raise ImportError(
                    "tab_transformer_pytorch is required to load a native "
                    "FT-Transformer model."
                )
            n_features = payload["n_features"]
            p = instance.params
            model = FTTransformer(
                categories=(),
                num_continuous=n_features,
                dim=p.get("dim", 32),
                depth=p.get("depth", 4),
                heads=p.get("heads", 4),
                dim_out=1,
                attn_dropout=p.get("attn_dropout", 0.1),
                ff_dropout=p.get("ff_dropout", 0.1),
            )
            model.load_state_dict(payload["state_dict"])
            model.eval()
            instance.model = model
            instance.scaler = payload["scaler"]

        logger.info("FT-Transformer model loaded ← %s", path)
        return instance
