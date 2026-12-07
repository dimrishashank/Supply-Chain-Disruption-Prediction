"""
FT-Transformer Model — Supply Chain Disruption Classification
=============================================================
Attention-based tabular neural model using PyTorch and
tab_transformer_pytorch.FTTransformer with deterministic seeding,
class-weighted BCE loss, and early stopping.
"""

from __future__ import annotations

import sys
import os
import logging
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from tab_transformer_pytorch import FTTransformer
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import FT_TRANSFORMER_PARAMS, RANDOM_STATE, MODELS_DIR

logger = logging.getLogger(__name__)


class FTTransformerModel:
    """FT-Transformer for binary supply-chain disruption classification."""

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or FT_TRANSFORMER_PARAMS.copy()
        self.model: Optional[FTTransformer] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: list[str] = []
        self.threshold: float = 0.5

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "FTTransformerModel":
        if hasattr(X_train, "columns"):
            self.feature_names = list(X_train.columns)

        torch.manual_seed(RANDOM_STATE)
        np.random.seed(RANDOM_STATE)

        X_arr = np.asarray(X_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.float32)

        # Chronological 15% validation split (fit scaler on train portion only)
        n_val = max(1, int(len(X_arr) * 0.15))
        X_tr_raw, X_val_raw = X_arr[:-n_val], X_arr[-n_val:]
        y_tr, y_val = y_arr[:-n_val], y_arr[-n_val:]

        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(X_tr_raw).astype(np.float32)
        X_val = self.scaler.transform(X_val_raw).astype(np.float32)

        device = torch.device("cpu")
        p = self.params
        model = FTTransformer(
            categories=(),
            num_continuous=X_tr.shape[1],
            dim=p.get("dim", 32),
            depth=p.get("depth", 3),
            heads=p.get("heads", 4),
            dim_out=1,
            attn_dropout=p.get("attn_dropout", 0.15),
            ff_dropout=p.get("ff_dropout", 0.15),
        ).to(device)

        n_pos = float(np.sum(y_tr == 1))
        n_neg = float(np.sum(y_tr == 0))
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=p.get("learning_rate", 1e-3), weight_decay=1e-4)

        train_ds = TensorDataset(
            torch.tensor(X_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1),
        )
        train_loader = DataLoader(train_ds, batch_size=p.get("batch_size", 64), shuffle=True)

        t_X_val = torch.tensor(X_val, dtype=torch.float32, device=device)
        t_y_val = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)

        best_val_loss = float("inf")
        patience, patience_counter = 6, 0
        best_state = None
        epochs = p.get("epochs", 35)

        for _ in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                logits = model(torch.empty(xb.size(0), 0, dtype=torch.long, device=device), xb)
                loss = criterion(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(torch.empty(t_X_val.size(0), 0, dtype=torch.long, device=device), t_X_val)
                val_loss = criterion(val_logits, t_y_val).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model = model

        # Tune threshold on validation split
        with torch.no_grad():
            val_proba = torch.sigmoid(
                model(torch.empty(t_X_val.size(0), 0, dtype=torch.long), t_X_val)
            ).squeeze(-1).numpy()

        if len(np.unique(y_val)) == 2:
            best_thr, best_f1 = 0.5, -1.0
            for thr in np.linspace(0.20, 0.80, 25):
                score = f1_score(y_val.astype(int), (val_proba >= thr).astype(int), zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_thr = float(thr)
            self.threshold = best_thr

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler.transform(X_arr).astype(np.float32)
        t_X = torch.tensor(X_scaled, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.empty(t_X.size(0), 0, dtype=torch.long), t_X)
        return torch.sigmoid(logits).squeeze(-1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def save(self, path: Optional[str | Path] = None) -> Path:
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        path = Path(path) if path else MODELS_DIR / "ft_transformer_model.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "feature_names": self.feature_names,
                "params": self.params,
                "scaler": self.scaler,
                "state_dict": self.model.state_dict(),
                "n_features": self.scaler.n_features_in_,
                "threshold": self.threshold,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Optional[str | Path] = None) -> "FTTransformerModel":
        path = Path(path) if path else MODELS_DIR / "ft_transformer_model.pkl"
        payload = joblib.load(path)
        inst = cls(params=payload.get("params"))
        inst.feature_names = payload.get("feature_names", [])
        inst.scaler = payload["scaler"]
        inst.threshold = float(payload.get("threshold", 0.5))

        p = inst.params
        model = FTTransformer(
            categories=(),
            num_continuous=payload["n_features"],
            dim=p.get("dim", 32),
            depth=p.get("depth", 3),
            heads=p.get("heads", 4),
            dim_out=1,
            attn_dropout=p.get("attn_dropout", 0.15),
            ff_dropout=p.get("ff_dropout", 0.15),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()
        inst.model = model
        return inst
