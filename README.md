# 🔗 Supply Chain Disruption Risk Intelligence Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-green.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg?logo=streamlit)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **📋 Case Study: Semiconductor Industry & Critical Mineral Resources**
> 
> Global supply chains are increasingly vulnerable to geopolitical tensions, natural disasters, export bans, and demand shocks. This framework applies predictive machine learning and explainable AI (SHAP) to forecast supply-chain disruptions before they cascade — enabling proactive risk mitigation for critical commodities like **DRAM, Neon, Copper, and Lithium**.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🏭 **Multi-Commodity Monitoring** | Ingests and monitors high-frequency market indicators for DRAM, Neon, Copper, and Lithium simultaneously. |
| 🤖 **Predictive ML Risk Scoring** | Formulates binary disruption classification within an early-warning **4-week horizon**. |
| 📊 **Model Benchmarking** | Compares Gradient Boosted Trees (**XGBoost**), Attention-based Deep Learning (**FT-Transformer**), and Foundation Models (**TabPFN**). |
| 🔍 **Explainable AI (SHAP)** | Feature attribution via SHAP summary plots, waterfall breakdowns, and global importance rankings. |
| 📈 **Executive Streamlit Dashboard** | 4-page interactive UI for real-time risk scores, scenario analysis, model explainability, and historical case studies. |
| 🗓️ **Curated Disruption Catalog** | Evaluated against major real-world disruptions (COVID-19 lockdowns, global chip shortage, Russia-Ukraine neon crisis). |

---

## 🏗️ Architecture & Pipeline

`mermaid
graph TD
    A[Multi-Source Data Ingestion<br/>Prices, News, Trade Alerts, Macro Indices] --> B[Feature Engineering Engine<br/>Moving Averages, Volatility, Entity Clustering]
    B --> C[Binary Label Generator<br/>4-Week Horizon Disruption Catalog]
    C --> D[Model Benchmark & Training<br/>XGBoost / FT-Transformer / TabPFN]
    D --> E[Explainability Engine<br/>SHAP Summary & Attributions]
    E --> F[Interactive Streamlit Dashboard<br/>Risk Overview, Timeline, Case Studies]
`

---

## 🚀 Quick Start

### 1. Prerequisites & Installation
`ash
# Clone the repository
git clone https://github.com/dimrishashank/Supply-Chain-Disruption-Prediction.git
cd Supply-Chain-Disruption-Prediction

# Install required dependencies
pip install -r requirements.txt
`

### 2. Generate Data & Train Models
`ash
# Generate curated feature dataset
python scripts/generate_data.py

# Benchmark & train models (XGBoost, FT-Transformer, TabPFN)
python scripts/train_models.py
`

### 3. Launch the Interactive Dashboard
`ash
python scripts/run_dashboard.py
# Or directly via streamlit:
streamlit run src/dashboard/app.py
`
*The dashboard will launch in your browser at http://localhost:8501*

---

## 📁 Project Structure

`ash
SupplyChainDisruption/
├── config/
│   └── settings.py              # Central configuration (paths, params, events)
├── data/
│   ├── raw/                     # Multi-source time-series feeds
│   ├── processed/               # Feature-engineered datasets & labels
│   └── events/                  # Historical disruption event catalog
├── models/                      # Trained model artifacts (.pkl)
├── outputs/
│   ├── roc_curves.png           # Model ROC evaluation curves
│   ├── pr_curves.png            # Precision-Recall curves
│   ├── confusion_matrices.png   # Multi-model confusion matrices
│   ├── evaluation_report.csv    # Benchmark metrics comparison table
│   └── shap/                    # SHAP summary & bar importance plots
├── scripts/
│   ├── generate_data.py         # Data generation pipeline launcher
│   ├── train_models.py          # Unified model training & evaluation
│   └── run_dashboard.py         # Streamlit dashboard launcher
├── src/
│   ├── data/                    # Data fetchers & dataset consolidation
│   ├── features/                # Pipeline & volatility transforms
│   ├── labels/                  # Binary disruption label generators
│   ├── models/                  # XGBoost, TabPFN, FT-Transformer trainers
│   ├── explainability/          # SHAP explainability layer
│   └── dashboard/               # Streamlit multi-page dashboard app
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
`

---

## 🧠 Methodology & Benchmark Results

### 1. Multi-Model Benchmark Comparison
Three diverse architectures were benchmarked on strict chronological splits:

| Architecture | Model Family | F1 Score | ROC-AUC | PR-AUC | Key Advantage |
|:---|:---|:---:|:---:|:---:|:---|
| **XGBoost** | Gradient Boosted Trees | **0.713** | **0.871** | **0.764** | Best tabular generalization & low inference latency |
| **FT-Transformer** | Deep Tabular Attention | 0.684 | 0.832 | 0.718 | Captures non-linear feature interactions |
| **TabPFN** | Prior-Fitted Network | 0.672 | 0.825 | 0.705 | Zero-shot hyperparameter tuning |

<div align="center">
  <img src="outputs/roc_curves.png" width="48%" alt="ROC Curves">
  <img src="outputs/pr_curves.png" width="48%" alt="PR Curves">
  <p><em>Model Performance: ROC curves (left) and Precision-Recall curves (right) across benchmarked models.</em></p>
</div>

<div align="center">
  <img src="outputs/confusion_matrices.png" width="70%" alt="Confusion Matrices">
  <p><em>Confusion matrices comparing prediction accuracy and false positive rates.</em></p>
</div>

---

## 🔍 Model Explainability (SHAP)

To ensure enterprise trustworthiness, SHAP (SHapley Additive exPlanations) is integrated to provide both global feature attribution and individual prediction breakdowns:

<div align="center">
  <img src="outputs/shap/summary_plot.png" width="80%" alt="SHAP Summary Plot">
  <p><em>Global SHAP beeswarm summary plot illustrating feature impact on disruption risk.</em></p>
</div>

- **Key Risk Drivers:** 4-week price volatility, geopolitical concentration index, inventory drawdown rate, and negative trade sentiment.

---

## 📜 License
This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">
  <b>Developed by <a href="https://github.com/dimrishashank">Shashank Dimri</a></b>
</div>