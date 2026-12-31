# Supply Chain Disruption Prediction System

[![CI pytest](https://github.com/dimrishashank/Supply-Chain-Disruption-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/dimrishashank/Supply-Chain-Disruption-Prediction/actions/workflows/ci.yml)

**Repository maintainer:** Shashank Dimri  
**Project Type:** Collaborative supply-chain forecasting project

An end-to-end early-warning machine learning system for forecasting **4-week-ahead critical material supply chain disruptions** across four strategic commodities (**Copper**, **Lithium**, **DRAM**, and **Neon**) using real historical market prices, macro volatility (`^VIX`), trade-policy alerts, and historical disruption signals — backed by `TreeExplainer` SHAP attributions and an interactive 4-page Streamlit dashboard.

---

<!-- measurement-notes-v2 -->
> **[Check the panel, compare model scores and time a local SQLite JOIN](docs/measurement-notes.md)**
> The three-person project originated in a mentoring programme at Pheme Software. The public evaluation uses 18 inputs, including three shifted disruption features. The four-week label horizon deserves a separate check at the date boundary.
<!-- /measurement-notes-v2 -->

## Architecture Overview

<p align="center">
  <img src="assets/graphics/pipeline-architecture.svg" alt="Supply Chain Disruption Forecasting & Explainable AI Architecture" width="100%"/>
</p>

> **Data Provenance & Scope:** Every dataset committed in this repository is sourced from **public data** — Yahoo Finance market proxies (`HG=F`, `LIT`, `MU`, `LIN`, `^VIX`), documented public historical disruption events (`2018–2024`), and curated Global Trade Alert (GTA) interventions. **No proprietary or employer-internal data is included.**

## Key Highlights

- **Real Market & Policy Data Pipeline:** Fetches weekly market series from Yahoo Finance (`HG=F`, `LIT`, `MU`, `LIN`, and macro `^VIX`), integrates curated trade-policy alerts and historical ground-truth disruption events (2018–2024), and builds a consolidated weekly panel (exact **`1,308`** labeled samples across 4 resources: `327` each; raw `combined_weekly.csv` has `1,356` rows before `12`-week rolling warm-up drops `48` rows; zero missing values).
- **Feature construction:** Uses `18` model inputs (`8` rolling price/market dynamics + `3` macro `^VIX` + `4` supply/trade-policy indicators + **`3` `shift(4)` lagged disruption-memory features**) and excludes raw non-stationary price/volume levels from model inputs.
- **Chronological Evaluation:** Trained and evaluated on a strict date-based 80/20 chronological split (`1,044` training rows / `264` out-of-sample test rows spanning all 4 commodities) with validation-only F1 decision-threshold tuning.
- **Multi-Model Comparison:** Benchmarks **XGBoost**, **LightGBM**, and **FT-Transformer** (`tab-transformer-pytorch`) on identical splits with Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and training latency.
- **Real Explainability & Interactive UI:** Computes full `(1308, 18)` per-sample SHAP values (`outputs/shap/shap_values.npz`) and serves them live in a 4-page Streamlit application (`src/dashboard/app.py`) alongside historical disruption case studies backed directly by `data/processed/labeled_dataset.csv`.

---

## Monitored Commodities & Data Sources

| Commodity | Proxy Ticker | Source | Samples (`labeled_dataset.csv`) |
|---|---|---|---|
| **Copper** | `HG=F` | Yahoo Finance | 327 weekly rows |
| **Lithium** | `LIT` | Yahoo Finance | 327 weekly rows |
| **DRAM** | `MU` | Yahoo Finance | 327 weekly rows |
| **Neon** | `LIN` | Yahoo Finance | 327 weekly rows |
| **Macro Volatility** | `^VIX` | Yahoo Finance | Paired weekly macro series |

- **Labeled Date Span:** `2018-04-02` to `2024-07-01` (`1,308` total rows: `504` positives / `804` negatives)
- **Disruption Ground Truth:** 8 documented historical supply-chain disruption events (2018–2024) in [`config/settings.py`](config/settings.py) and [`data/events/disruption_catalog.json`](data/events/disruption_catalog.json), paired with trade restriction and policy shock records in `data/raw/`.

---

## Feature schema (18 Model Inputs)

All tree and transformer models operate exclusively on these 18 scale-invariant features:

- **Price & Market Dynamics:** `price_change_4w`, `price_change_12w`, `price_volatility_4w`, `price_volatility_12w`, `price_momentum`, `price_acceleration`, `drawdown_12w`, `volume_ratio_4w`
- **Macro Volatility (`^VIX`):** `vix_close`, `vix_ma_4w`, `vix_change_4w`
- **Supply & Trade Policy Exposure:** `country_concentration`, `trade_restriction_active`, `export_restriction_active`, `policy_shock_active`
- **Lagged disruption history (`shift(4)`):** `past_disruption_weeks`, `historical_risk_score`, `time_since_last_disruption`

Top global SHAP drivers (`outputs/shap/feature_importance.csv`): `time_since_last_disruption` (`2.0768`), `vix_ma_4w` (`1.1594`), `price_volatility_12w` (`0.6438`), `country_concentration` (`0.4727`), `past_disruption_weeks` (`0.4598`), `historical_risk_score` (`0.4434`), `vix_change_4w` (`0.3950`), `price_momentum` (`0.2931`), `vix_close` (`0.2228`).

---

## Benchmark Results (Chronological Hold-Out Test Split)

Evaluated on the `264`-row out-of-sample chronological test set (`1,044 / 264` = `79.82% / 20.18%`, `outputs/evaluation_report.csv` & `outputs/baseline_comparison.csv`):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Dummy (`most_frequent`) | 0.6591 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3409 |
| Logistic Regression | 0.7121 | 0.6250 | 0.3889 | 0.4795 | 0.7418 | 0.5949 |
| **XGBoost** *(default thr `0.55`)* | **0.8068** | **0.9535** | 0.4556 | **0.6165** | **0.8526** | **0.8315** |
| LightGBM | 0.7955 | 0.8750 | 0.4667 | 0.6087 | 0.8368 | 0.7901 |
| FT-Transformer | 0.6288 | 0.4630 | **0.5556** | 0.5051 | 0.6265 | 0.4210 |

- **Metric Clarification:** XGBoost (`0.8526` ROC-AUC) leads **FT-Transformer** (`0.6265`) by **`+0.2261` ROC-AUC points** (`+36.1%` relative), **Logistic Regression** (`0.7418`) by **`+0.1108` points** (`+14.9%` relative), and **LightGBM** (`0.8368`) by `+0.0158` points.
- **Zero-SHAP Diagnostic:** `policy_shock_active` has `0.0` mean SHAP importance because only **`12 / 1,044` (`1.15%`)** training rows are non-zero (`36 / 1,308` overall), so tree splits favor denser correlated risk features (`time_since_last_disruption`, `vix_ma_4w`, `price_volatility_12w`).

### Precision–Recall Threshold Trade-off (`scripts/run_baselines_and_thresholds.py` → `outputs/xgb_threshold_sweep.csv`)

At the saved threshold (`0.55`), XGBoost favors ultra-low false alarms (`95.35%` precision, `45.56%` recall). Lowering the alert threshold substantially improves early-warning coverage:

| Threshold | Accuracy | Precision | Recall | F1 Score | Flagged Weeks |
|---:|---:|---:|---:|---:|---:|
| `0.20` | 0.8371 | 0.8133 | **0.6778** | **0.7394** | 75 |
| `0.40` | **0.8409** | 0.9138 | 0.5889 | 0.7162 | 58 |
| `0.50` | 0.8182 | 0.9375 | 0.5000 | 0.6522 | 48 |
| `0.60` | 0.7879 | **1.0000** | 0.3778 | 0.5484 | 34 |

<p align="center">
  <img src="outputs/roc_curves.png" alt="ROC Curves Across Evaluated Models" width="48%"/>
  <img src="outputs/shap/bar_plot.png" alt="Global SHAP Feature Importance" width="48%"/>
</p>

---

## Project Structure

```text
SupplyChainDisruption/
├── assets/
│   └── graphics/pipeline-architecture.svg
├── config/
│   ├── __init__.py
│   └── settings.py                  # Paths, tickers, disruption catalog, model hyperparameters
├── data/
│   ├── events/disruption_catalog.json
│   ├── processed/                   # feature_dataset.csv, labeled_dataset.csv, risk_scores.csv, risk_timeline.csv
│   └── raw/                         # Commodity finance/GDELT/weekly CSVs, macro_vix.csv, trade alerts, ground truth
├── models/                          # Saved xgboost_model.pkl, lightgbm_model.pkl, ft_transformer_model.pkl
├── outputs/
│   ├── evaluation_report.csv        # Benchmark metrics across XGBoost, LightGBM, FT-Transformer
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── confusion_matrices.png
│   └── shap/                        # feature_importance.csv, bar_plot.png, summary_plot.png, shap_values.npz
├── scripts/
│   ├── generate_data.py             # Fetch/consolidate real datasets & engineer causal features/labels
│   ├── train_models.py              # Chronological split training, evaluation plots, global SHAP
│   ├── run_inference.py             # Batch risk scoring & per-sample (1308, 18) SHAP matrix generation
│   └── run_dashboard.py             # Launcher for the 4-page Streamlit dashboard
├── src/
│   ├── data/                        # Finance, GDELT, trade alerts, ground truth & consolidation modules
│   ├── features/                    # Price, macro, event, trade policy, and lagged causal features
│   ├── labels/                      # 4-week ahead disruption label generation
│   ├── models/                      # XGBoost, LightGBM, FT-Transformer, trainer & evaluator
│   ├── explainability/              # TreeExplainer / KernelExplainer SHAP plots and attribution helpers
│   └── dashboard/app.py             # 4-page interactive Streamlit dashboard
├── tests/
│   └── test_pipeline.py             # Automated data integrity, schema, artifact & Streamlit AppTest suite
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
# 1. Build consolidated dataset, causal features, and 4-week ahead labels
python scripts/generate_data.py

# 2. Train XGBoost, LightGBM, and FT-Transformer + generate evaluation curves & SHAP plots
python scripts/train_models.py

# 3. Compute risk timeline predictions and per-sample SHAP matrix
python scripts/run_inference.py

# 4. Run automated verification suite (data, models, artifacts, and all 4 dashboard pages)
pytest -v
```

### 3. Launch the Interactive Dashboard

```bash
python scripts/run_dashboard.py
```

Or run Streamlit directly:

```bash
streamlit run src/dashboard/app.py
```

---

## Testing

[`tests/test_pipeline.py`](tests/test_pipeline.py) verifies:
1. Raw data loaders return valid, populated schemas (`test_raw_loaders_return_real_columns`).
2. Processed dataset integrity with zero missing values and no future-label leakage (`test_labeled_dataset_integrity_and_no_leakage`).
3. All saved models match the 18-feature schema (`test_all_saved_models_align_with_feature_schema`).
4. Inference risk timelines and non-object `shap_values.npz` artifacts exist and match shape (`test_shap_and_inference_artifacts_present`).
5. All 4 pages of the Streamlit dashboard render cleanly via `AppTest` with zero runtime exceptions (`test_streamlit_dashboard_all_pages_error_free`).
