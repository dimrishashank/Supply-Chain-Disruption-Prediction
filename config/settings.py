"""
Supply Chain Risk Intelligence Framework — Global Configuration
================================================================
Central configuration for data generation, feature engineering,
model training, and dashboard settings.
"""

import os
from pathlib import Path

# ── Project Paths ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVENTS_DATA_DIR = DATA_DIR / "events"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create directories if they don't exist
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, EVENTS_DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Resources (Case Study: Semiconductor) ──────────────────
RESOURCES = ["DRAM", "Neon", "Copper", "Lithium"]

# ── Data Generation Settings ───────────────────────────────
DATA_START_DATE = "2019-01-07"   # First Monday of 2019
DATA_END_DATE = "2025-06-30"
FREQUENCY = "W-MON"             # Weekly, anchored on Monday

# ── Historical Disruption Events Catalog ───────────────────
# Each event: (start_date, end_date, resources_affected, description)
DISRUPTION_EVENTS = [
    {
        "start": "2020-03-02",
        "end": "2020-09-28",
        "resources": ["DRAM", "Neon", "Copper", "Lithium"],
        "description": "COVID-19 supply chain collapse",
        "severity": 0.8,
    },
    {
        "start": "2021-01-04",
        "end": "2021-12-27",
        "resources": ["DRAM", "Neon"],
        "description": "Global chip shortage",
        "severity": 0.9,
    },
    {
        "start": "2022-02-28",
        "end": "2022-09-26",
        "resources": ["Neon", "DRAM"],
        "description": "Ukraine/Russia conflict — Neon supply crisis",
        "severity": 0.95,
    },
    {
        "start": "2023-04-03",
        "end": "2023-09-25",
        "resources": ["Copper", "Lithium"],
        "description": "China export restrictions on critical minerals",
        "severity": 0.7,
    },
    {
        "start": "2024-01-01",
        "end": "2024-12-30",
        "resources": ["DRAM"],
        "description": "AI boom — DRAM/HBM tightening",
        "severity": 0.85,
    },
]

# ── Feature Engineering Parameters ─────────────────────────
PRICE_FEATURES = {
    "ma_windows": [7, 30],           # Moving average windows (days)
    "volatility_windows": [14, 30],  # Rolling std dev windows
    "change_windows": [7, 30],       # Price change % windows
}

NEWS_KEYWORDS = [
    "strike", "sanction", "shortage", "factory_fire",
    "earthquake", "AI_demand", "export_ban", "war",
]

# ── Label Generation ───────────────────────────────────────
LABEL_HORIZON_WEEKS = 4  # Risk=1 if disruption begins within N weeks

# ── Model Training ─────────────────────────────────────────
TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "use_label_encoder": False,
}

FT_TRANSFORMER_PARAMS = {
    "dim": 32,
    "depth": 4,
    "heads": 4,
    "attn_dropout": 0.1,
    "ff_dropout": 0.1,
    "epochs": 50,
    "learning_rate": 1e-3,
    "batch_size": 64,
}

# ── Country Concentration Baselines ────────────────────────
# Percentage of global supply from the dominant country
COUNTRY_CONCENTRATION = {
    "DRAM":    {"country": "South Korea", "concentration": 0.72},
    "Neon":    {"country": "Ukraine",     "concentration": 0.54},
    "Copper":  {"country": "Chile",       "concentration": 0.28},
    "Lithium": {"country": "Australia",   "concentration": 0.47},
}

# ── Dashboard Settings ─────────────────────────────────────
DASHBOARD_TITLE = "Supply Chain Risk Intelligence Framework"
DASHBOARD_SUBTITLE = "Case Study: Semiconductor Industry"
RISK_THRESHOLDS = {"low": 0.3, "medium": 0.6, "high": 0.8}
