"""
evaluate_model.py
─────────────────
Loads the saved Random Forest model and scaler, evaluates it on the
test set, prints a full classification report, and saves a confusion
matrix image to static/images/confusion_matrix.png.
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)

from data_preprocessing import load_and_preprocess

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest_model.pkl")
IMG_DIR    = os.path.join(BASE_DIR, "static", "images")


def evaluate():
    print("=" * 60)
    print("  PREDICTIVE MAINTENANCE - MODEL EVALUATION")
    print("=" * 60)

    _, X_test, _, y_test, _ = load_and_preprocess(save_scaler=False)
    model = joblib.load(MODEL_PATH)

    y_pred     = model.predict(X_test)
    y_prob     = model.predict_proba(X_test)[:, 1]
    acc        = accuracy_score(y_test, y_pred)
    roc_auc    = roc_auc_score(y_test, y_prob)

    print(f"\nAccuracy : {acc:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Failure"]))

    # ── Confusion Matrix plot ────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    os.makedirs(IMG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Failure"],
                yticklabels=["Normal", "Failure"], ax=ax)
    ax.set_title("Confusion Matrix — Random Forest", fontsize=14, pad=12)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    out_path = os.path.join(IMG_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n[Evaluate] Confusion matrix saved -> {out_path}")
    print("=" * 60)
    return acc, roc_auc


if __name__ == "__main__":
    evaluate()
