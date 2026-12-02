"""
prediction.py
──────────────
Provides prediction functions for single and batch predictions.
Uses the trained Random Forest model and scaler.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from typing import Dict, List

# Make src/ importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import preprocess_single, TYPE_MAP

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

_CACHED_MODEL = None
_CACHED_SCALER = None


def get_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = joblib.load(MODEL_PATH)
    return _CACHED_MODEL


def get_scaler():
    global _CACHED_SCALER
    if _CACHED_SCALER is None:
        _CACHED_SCALER = joblib.load(SCALER_PATH)
    return _CACHED_SCALER


def predict_single(input_dict: Dict) -> Dict:
    """
    Make a single prediction for machine failure.

    Parameters
    ----------
    input_dict : dict
        Keys: type, air_temp, process_temp, rot_speed, torque, tool_wear

    Returns
    -------
    dict
        {
            "prediction": 0 or 1,
            "probability": float (probability of failure),
            "label": "Normal", "Warning", or "Failure",
            "failure_type": str (description),
            "recommendation": str (action to take)
        }
    """
    try:
        # Preprocess input
        X_scaled = preprocess_single(input_dict)
        
        # Load model
        model = get_model()
        
        # Make prediction
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        
        # Determine label based on probability
        if prediction == 0:
            label = "Normal"
            failure_type = "None"
            recommendation = "Machine operating normally. Continue regular maintenance schedule."
        elif probability < 0.5:
            label = "Normal"
            failure_type = "None"
            recommendation = "Machine operating normally. Continue regular maintenance schedule."
        elif probability < 0.75:
            label = "Warning"
            failure_type = "Predictive Maintenance Alert"
            recommendation = "Monitor closely. Schedule preventive maintenance in 2-3 weeks."
        else:
            label = "Failure"
            failure_type = "High Risk - Potential Imminent Failure"
            recommendation = "URGENT: Schedule immediate maintenance. High probability of failure."
        
        return {
            "prediction": int(prediction),
            "probability": float(probability),
            "label": label,
            "failure_type": failure_type,
            "recommendation": recommendation
        }
    except Exception as e:
        return {
            "error": str(e),
            "prediction": 0,
            "probability": 0.0,
            "label": "Unknown",
            "failure_type": "Error",
            "recommendation": f"Error occurred: {str(e)}"
        }


def predict_batch_from_csv(csv_path: str) -> pd.DataFrame:
    """
    Make batch predictions from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to CSV with columns: Type, Air temperature [K], Process temperature [K],
        Rotational speed [rpm], Torque [Nm], Tool wear [min]

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns: Prediction, Probability, Status
    """
    try:
        # Load CSV
        df = pd.read_csv(csv_path)
        
        # Load model and scaler
        model = get_model()
        scaler = get_scaler()
        
        # Encode Type
        type_col = df["Type"].map(TYPE_MAP)
        
        # Prepare features
        feature_cols = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
        
        # Build feature matrix with encoded types
        X = df[feature_cols].copy()
        X["Type"] = type_col
        X = X[feature_cols].values
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        statuses = ["Failure" if p == 1 else "Normal" for p in predictions]
        
        # Add predictions to dataframe
        df["Prediction"] = predictions
        df["Probability"] = probabilities
        df["Status"] = statuses
        
        return df
        
    except Exception as e:
        print(f"[Prediction] [ERROR] Batch prediction failed: {e}")
        return None


if __name__ == "__main__":
    # Example single prediction
    test_input = {
        "type": "M",
        "air_temp": 298.1,
        "process_temp": 308.6,
        "rot_speed": 1551,
        "torque": 42.8,
        "tool_wear": 15,
    }
    result = predict_single(test_input)
    print("Single Prediction Result:", result)
