"""
data_preprocessing.py
─────────────────────
Loads the AI4I 2020 Predictive Maintenance dataset, cleans it,
encodes categorical features, scales numerical features and
returns train/test splits ready for model training.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "predictive_maintenance.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ── Type encoding map ───────────────────────────────────────────────────────
TYPE_MAP = {"L": 0, "M": 1, "H": 2}


def load_and_preprocess(data_path: str = DATA_PATH, save_scaler: bool = True):
    """
    Load, clean and preprocess the dataset.

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy arrays
    feature_names                    : list[str]
    """
    # -- Load ----------------------------------------------------------------
    df = pd.read_csv(data_path)
    print(f"[Preprocessing] Loaded dataset: {df.shape[0]} rows x {df.shape[1]} cols")

    # -- Drop irrelevant columns ---------------------------------------------
    df.drop(columns=["UDI", "Product ID"], inplace=True)

    # -- Drop individual failure-type columns (used only for display) --------
    failure_type_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    df.drop(columns=failure_type_cols, inplace=True)

    # -- Handle missing values ------------------------------------------------
    df.dropna(inplace=True)
    print(f"[Preprocessing] After cleaning: {df.shape[0]} rows")

    # -- Encode Type ---------------------------------------------------------
    df["Type"] = df["Type"].map(TYPE_MAP)

    # -- Features & Target ---------------------------------------------------
    feature_names = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    X = df[feature_names].values
    y = df["Machine failure"].values

    print(f"[Preprocessing] Class distribution - Normal: {(y==0).sum()}, Failure: {(y==1).sum()}")

    # ── Train / Test split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Scale ───────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    if save_scaler:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        print(f"[Preprocessing] Scaler saved -> {SCALER_PATH}")

    return X_train, X_test, y_train, y_test, feature_names


_CACHED_SCALER = None


def get_scaler():
    global _CACHED_SCALER
    if _CACHED_SCALER is None:
        _CACHED_SCALER = joblib.load(SCALER_PATH)
    return _CACHED_SCALER


def preprocess_single(input_dict: dict):
    """
    Preprocess a single prediction input dict.

    Parameters
    ----------
    input_dict : keys -> type, air_temp, process_temp, rot_speed, torque, tool_wear

    Returns
    -------
    numpy array of shape (1, 6), scaled
    """
    scaler = get_scaler()
    type_val = TYPE_MAP.get(str(input_dict.get("type", "M")).upper(), 1)
    row = np.array([[
        type_val,
        float(input_dict["air_temp"]),
        float(input_dict["process_temp"]),
        float(input_dict["rot_speed"]),
        float(input_dict["torque"]),
        float(input_dict["tool_wear"]),
    ]])
    return scaler.transform(row)


def generate_test_100(data_path: str = DATA_PATH):
    """Generate test_100_records.csv — 100 random samples without the target column."""
    df = pd.read_csv(data_path)
    sample = df.sample(n=100, random_state=7).reset_index(drop=True)
    feature_cols = ["Type", "Air temperature [K]", "Process temperature [K]",
                    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
    out_path = os.path.join(BASE_DIR, "data", "test_100_records.csv")
    sample[feature_cols].to_csv(out_path, index=False)
    print(f"[Preprocessing] test_100_records.csv saved -> {out_path}")


if __name__ == "__main__":
    load_and_preprocess()
    generate_test_100()
