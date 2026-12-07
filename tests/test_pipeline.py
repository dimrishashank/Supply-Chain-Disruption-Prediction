"""End-to-end automated test suite for Supply Chain Disruption Prediction."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR, MODELS_DIR, RESOURCES
from src.data.price_data import load_all_prices
from src.data.events_data import load_all_events
from src.models.trainer import ModelTrainer, _NON_FEATURE_COLS
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel
from src.models.ft_transformer import FTTransformerModel


def test_raw_loaders_return_real_columns():
    prices = load_all_prices()
    assert {"date", "resource", "price", "volume", "vix_close"}.issubset(prices.columns)
    assert sorted(prices["resource"].unique().tolist()) == sorted(RESOURCES)

    events = load_all_events()
    assert {"date", "resource", "trade_restriction_active", "disruption_active"}.issubset(events.columns)


def test_labeled_dataset_integrity_and_no_leakage():
    df = pd.read_csv(PROCESSED_DATA_DIR / "labeled_dataset.csv", parse_dates=["date"])
    assert len(df) > 1000
    assert int(df.isna().sum().sum()) == 0

    trainer = ModelTrainer()
    X_tr, X_te, y_tr, y_te = trainer.prepare_data()
    assert len(X_tr) > 0 and len(X_te) > 0
    assert trainer.train_df["date"].max() < trainer.test_df["date"].min()

    # No excluded ground-truth or raw level column in model features
    assert set(trainer.feature_names).isdisjoint(_NON_FEATURE_COLS)
    # Both train and test must contain positive and negative targets
    assert len(np.unique(y_tr)) == 2 and len(np.unique(y_te)) == 2
    assert trainer.train_df.groupby("resource")["risk_label"].sum().min() > 0


def test_all_saved_models_align_with_feature_schema():
    trainer = ModelTrainer()
    _, X_te, _, _ = trainer.prepare_data()

    for cls in (XGBoostModel, LightGBMModel, FTTransformerModel):
        mdl = cls.load()
        assert mdl.feature_names == trainer.feature_names
        proba = mdl.predict_proba(X_te)
        preds = mdl.predict(X_te)
        assert proba.shape == (len(X_te),)
        assert preds.shape == (len(X_te),)
        assert np.all((proba >= 0.0) & (proba <= 1.0))
        assert set(np.unique(preds)).issubset({0, 1})


def test_shap_and_inference_artifacts_present():
    report = pd.read_csv(OUTPUTS_DIR / "evaluation_report.csv")
    assert set(report["model"]) == {"XGBoost", "LightGBM", "FT-Transformer"}
    assert (report["roc_auc"] > 0.5).all()

    imp = pd.read_csv(OUTPUTS_DIR / "shap" / "feature_importance.csv")
    assert not imp["feature"].str.startswith("f0").any()
    assert (OUTPUTS_DIR / "shap" / "shap_values.npz").exists()

    timeline = pd.read_csv(PROCESSED_DATA_DIR / "risk_timeline.csv")
    scores = pd.read_csv(PROCESSED_DATA_DIR / "risk_scores.csv")
    assert len(scores) == len(RESOURCES)
    assert len(timeline) > 1000


def test_streamlit_dashboard_all_pages_error_free():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "src" / "dashboard" / "app.py"), default_timeout=20)
    at.run()
    assert len(at.exception) == 0

    for page_opt in at.radio[0].options[1:]:
        at.radio[0].set_value(page_opt).run()
        assert len(at.exception) == 0, f"Exception on page {page_opt}: {at.exception}"
