"""
Supply Chain Disruption Prediction — Global Configuration
=========================================================
Central configuration for data ingestion, feature engineering,
model training, and dashboard settings.
"""

from pathlib import Path

# ── Project Paths ───────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVENTS_DATA_DIR = DATA_DIR / "events"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, EVENTS_DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Resources & Market Proxies ─────────────────────────────
RESOURCES = ["DRAM", "Neon", "Copper", "Lithium"]

TICKERS = {
    "Copper": "HG=F",   # COMEX High-Grade Copper Futures
    "Lithium": "LIT",   # Global X Lithium & Battery Tech ETF
    "DRAM": "MU",       # Micron Technology (DRAM benchmark proxy)
    "Neon": "LIN",      # Linde plc (industrial & semiconductor gases)
}

MACRO_TICKER = "^VIX"   # CBOE Volatility Index (macro fear gauge)

# ── Data Collection Window ─────────────────────────────────
DATA_START_DATE = "2018-01-01"
DATA_END_DATE = "2024-06-30"
FREQUENCY = "W-MON"

# ── Documented Historical Disruption Events (2018–2024) ────
DISRUPTION_EVENTS = [
    {
        "id": 1,
        "start": "2019-07-04",
        "end": "2019-11-22",
        "resources": ["DRAM"],
        "description": "Japan–South Korea semiconductor chemical export restrictions",
        "severity": 0.65,
        "event_flags": {"export_restriction": 1, "war_conflict": 0, "policy_shock": 1},
    },
    {
        "id": 2,
        "start": "2020-03-02",
        "end": "2020-09-28",
        "resources": ["DRAM", "Neon", "Copper", "Lithium"],
        "description": "COVID-19 global manufacturing & logistics collapse",
        "severity": 0.85,
        "event_flags": {"export_restriction": 0, "war_conflict": 0, "policy_shock": 1},
    },
    {
        "id": 3,
        "start": "2021-01-04",
        "end": "2021-12-27",
        "resources": ["DRAM", "Neon"],
        "description": "Global semiconductor wafer & fab capacity shortage",
        "severity": 0.90,
        "event_flags": {"export_restriction": 0, "war_conflict": 0, "policy_shock": 0},
    },
    {
        "id": 4,
        "start": "2022-01-03",
        "end": "2022-11-28",
        "resources": ["Lithium"],
        "description": "EV battery demand surge & global lithium carbonate deficit",
        "severity": 0.85,
        "event_flags": {"export_restriction": 0, "war_conflict": 0, "policy_shock": 0},
    },
    {
        "id": 5,
        "start": "2022-02-28",
        "end": "2022-12-26",
        "resources": ["Neon", "DRAM"],
        "description": "Russia–Ukraine conflict — neon purification halt",
        "severity": 0.95,
        "event_flags": {"export_restriction": 1, "war_conflict": 1, "policy_shock": 1},
    },
    {
        "id": 6,
        "start": "2023-08-01",
        "end": "2023-12-25",
        "resources": ["DRAM", "Lithium"],
        "description": "China export controls on gallium, germanium, and battery graphite",
        "severity": 0.80,
        "event_flags": {"export_restriction": 1, "war_conflict": 0, "policy_shock": 1},
    },
    {
        "id": 7,
        "start": "2023-10-23",
        "end": "2024-02-26",
        "resources": ["Copper"],
        "description": "Cobre Panama copper mine protests & production halt",
        "severity": 0.75,
        "event_flags": {"export_restriction": 0, "war_conflict": 0, "policy_shock": 1},
    },
    {
        "id": 8,
        "start": "2024-03-04",
        "end": "2024-06-24",
        "resources": ["DRAM"],
        "description": "AI/HBM packaging bottleneck & enterprise DRAM tightening",
        "severity": 0.80,
        "event_flags": {"export_restriction": 0, "war_conflict": 0, "policy_shock": 0},
    },
]

# ── Feature Engineering Parameters (Weekly Windows) ────────
PRICE_FEATURES = {
    "ma_windows": [4, 12],          # 4-week (~1 mo) and 12-week (~1 qtr) MAs
    "volatility_windows": [4, 12],  # Rolling return/price volatility windows
    "change_windows": [4, 12],      # Multi-week % return windows
}

# ── Label & Split Configuration ────────────────────────────
LABEL_HORIZON_WEEKS = 4
TEST_SPLIT_RATIO = 0.20
RANDOM_STATE = 42

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 15,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

FT_TRANSFORMER_PARAMS = {
    "dim": 32,
    "depth": 3,
    "heads": 4,
    "attn_dropout": 0.15,
    "ff_dropout": 0.15,
    "epochs": 35,
    "learning_rate": 1e-3,
    "batch_size": 64,
}

# ── Country Supply Concentration Baselines ─────────────────
COUNTRY_CONCENTRATION = {
    "DRAM": {"country": "South Korea", "concentration": 0.72},
    "Neon": {"country": "Ukraine", "concentration": 0.54},
    "Copper": {"country": "Chile", "concentration": 0.28},
    "Lithium": {"country": "Australia", "concentration": 0.47},
}

# ── Dashboard Settings ─────────────────────────────────────
DASHBOARD_TITLE = "Supply Chain Disruption Prediction"
DASHBOARD_SUBTITLE = "Early-Warning Risk Intelligence across Critical Semiconductor & Battery Materials"
RISK_THRESHOLDS = {"low": 0.30, "medium": 0.60, "high": 0.80}
