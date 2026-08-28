"""
Supply Chain Risk Intelligence Framework - Inference Script
==========================================================
Generates the risk_scores.csv and risk_timeline.csv using the
trained XGBoost model on the feature dataset.
"""

import sys
import os
import joblib
import pandas as pd
from pathlib import Path

# Ensure project root is on the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR

def run_inference():
    print("Running inference to generate dashboard data...")
    
    feature_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
    model_path = Path("C:/Users/ACER/OneDrive/Desktop/SupplyChainDisruption/models/xgboost_model.pkl")
    
    if not feature_path.exists():
        print(f"Error: Feature dataset not found at {feature_path}")
        return
        
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}. Please run train_models.py first.")
        return
        
    # Load model and data
    print("Loading data and model...")
    df = pd.read_csv(feature_path, parse_dates=["date"])
    model_dict = joblib.load(model_path)
    model = model_dict["model"] if isinstance(model_dict, dict) else model_dict
    
    feature_cols = model_dict["feature_names"]
    
    X = df[feature_cols].copy()
    
    # Generate predictions
    print("Generating predictions...")
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        if probs.ndim > 1:
            risk_scores = probs[:, 1]
        else:
            risk_scores = probs
    else:
        risk_scores = model.predict(X)
        
    # Clip just in case
    df["risk_score"] = risk_scores
    df["risk_score"] = df["risk_score"].clip(0, 1)
    
    # Save full timeline
    timeline_df = df[["date", "resource", "risk_score"]]
    timeline_path = PROCESSED_DATA_DIR / "risk_timeline.csv"
    timeline_df.to_csv(timeline_path, index=False)
    print(f"Saved risk timeline to {timeline_path}")
    
    # Generate current scores (latest date per resource)
    latest_df = timeline_df.sort_values("date").groupby("resource").last().reset_index()
    scores_path = PROCESSED_DATA_DIR / "risk_scores.csv"
    latest_df[["resource", "risk_score"]].to_csv(scores_path, index=False)
    print(f"Saved current risk scores to {scores_path}")

if __name__ == "__main__":
    run_inference()
