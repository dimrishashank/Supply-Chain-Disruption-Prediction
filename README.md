# 🔗 Supply Chain Risk Intelligence Framework

> **📋 Case Study: Semiconductor Industry**

> *"Global semiconductor supply chains are increasingly vulnerable to geopolitical
> tensions, natural disasters, and demand shocks. This framework applies machine
> learning to predict supply-chain disruptions before they cascade — enabling
> proactive risk management for critical resources like DRAM, Neon, Copper, and Lithium."*

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🏭 **Multi-Resource Monitoring** | Tracks DRAM, Neon, Copper, and Lithium supply-chain signals simultaneously |
| 🤖 **ML-Driven Risk Scoring** | Binary classification predicting disruptions within a 4-week horizon |
| 📊 **Model Benchmarking** | Compares XGBoost, FT-Transformer, and TabPFN on identical data splits |
| 🔍 **SHAP Explainability** | Feature-level explanations for every prediction — know *why* risk is high |
| 📈 **Interactive Dashboard** | Premium Streamlit dashboard with risk overview, model performance, explainability, and historical case studies |
| 🗓️ **Historical Event Catalog** | Embeds real-world disruption events (COVID-19, chip shortage, Ukraine conflict) into synthetic data |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA GENERATION PIPELINE                       │
│  Synthetic prices · Inventory · Lead times · News sentiment · GPI  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     FEATURE ENGINEERING                             │
│  Moving averages · Volatility · Price change % · Country conc.     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     LABEL GENERATION                                │
│  Binary labels: disruption within 4-week horizon → label = 1       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     MODEL TRAINING & EVALUATION                     │
│  XGBoost  ·  FT-Transformer  ·  TabPFN                            │
│  Accuracy · Precision · Recall · F1 · ROC-AUC · PR-AUC            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     EXPLAINABILITY (SHAP)                           │
│  Summary plots · Feature importance · Waterfall per prediction     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     STREAMLIT DASHBOARD                             │
│  Risk Overview · Model Performance · Explainability · Case Studies │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python scripts/generate_data.py

# 3. Launch the dashboard
python scripts/run_dashboard.py
```

> **💡 Tip:** The dashboard works out of the box with demo data — no training required.
> To train models: `python scripts/train_models.py`

---

## 📁 Project Structure

```
SupplyChainDisruption/
├── config/
│   └── settings.py              # Central configuration (paths, params, events)
├── data/
│   ├── raw/                     # Generated raw time-series data
│   ├── processed/               # Feature-engineered datasets
│   └── events/                  # Historical disruption event catalog
├── models/                      # Saved trained model artifacts
├── outputs/
│   ├── plots/                   # Evaluation charts (ROC, PR, confusion)
│   └── shap/                    # SHAP summary and waterfall plots
├── scripts/
│   ├── generate_data.py         # 🏭 Data generation launcher
│   ├── train_models.py          # 🧠 Full training pipeline
│   └── run_dashboard.py         # 🚀 Dashboard launcher
├── src/
│   ├── data/
│   │   └── data_generator.py    # Synthetic data generation engine
│   ├── features/
│   │   └── feature_pipeline.py  # Feature engineering transforms
│   ├── labels/
│   │   └── label_generator.py   # Binary disruption labels
│   ├── models/
│   │   ├── trainer.py           # Unified model trainer
│   │   └── evaluator.py         # Metrics & comparison utilities
│   ├── explainability/
│   │   └── shap_explainer.py    # SHAP-based explanations
│   └── dashboard/
│       └── app.py               # 📊 Streamlit multi-page dashboard
├── requirements.txt
└── README.md                    # ← You are here
```

---

## 🧠 Methodology

### Problem Framing

We frame supply-chain disruption prediction as a **binary classification** task:

- **Input**: Weekly time-series features for each resource (price, inventory, lead time, sentiment, geopolitical index, country concentration)
- **Label**: `1` if a disruption event begins within the next **4 weeks**, else `0`
- **Output**: Risk probability score ∈ [0, 1]

### Label Generation

Labels are derived from a curated **disruption event catalog** containing real-world events:

| Event | Period | Resources | Severity |
|-------|--------|-----------|----------|
| COVID-19 Supply Chain Collapse | Mar–Sep 2020 | All 4 | 0.80 |
| Global Chip Shortage | Jan–Dec 2021 | DRAM, Neon | 0.90 |
| Ukraine/Russia Neon Crisis | Feb–Sep 2022 | Neon, DRAM | 0.95 |
| China Export Restrictions | Apr–Sep 2023 | Copper, Lithium | 0.70 |
| AI Boom — DRAM/HBM Tightening | Jan–Dec 2024 | DRAM | 0.85 |

### Model Benchmark

Three architectures are benchmarked under identical train/test splits:

| Model | Type | Key Properties |
|-------|------|----------------|
| **XGBoost** | Gradient-boosted trees | Fast, interpretable, strong baseline |
| **FT-Transformer** | Attention-based tabular model | Learns complex feature interactions |
| **TabPFN** | Prior-fitted network | Zero-shot, no hyperparameter tuning |

---

## 📊 Evaluation Metrics

| Metric | What it Measures |
|--------|------------------|
| **Accuracy** | Overall correctness |
| **Precision** | Of predicted disruptions, how many were real |
| **Recall** | Of real disruptions, how many were caught |
| **F1 Score** | Harmonic mean of precision & recall |
| **ROC-AUC** | Discrimination ability across thresholds |
| **PR-AUC** | Performance on the minority (disruption) class |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Language** | Python 3.10+ |
| **ML Framework** | XGBoost, PyTorch, TabPFN |
| **Tabular DL** | FT-Transformer (tab-transformer-pytorch) |
| **Explainability** | SHAP |
| **Visualisation** | Plotly, Matplotlib, Seaborn |
| **Dashboard** | Streamlit |
| **Data** | Pandas, NumPy, SciPy |
| **Testing** | Pytest |

---

## 📄 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2025 Supply Chain Risk Intelligence Framework Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<p align="center">
  Built with ❤️ for resilient supply chains
</p>
