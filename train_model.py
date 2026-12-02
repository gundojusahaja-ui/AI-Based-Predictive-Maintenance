"""
train_model.py
──────────────
Trains three classifiers on the predictive maintenance dataset,
prints a comparison table, and saves the best model (Random Forest).
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Make src/ importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)

from data_preprocessing import load_and_preprocess

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
MODEL_PATH  = os.path.join(MODEL_DIR, "random_forest_model.pkl")


def train_and_compare():
    print("=" * 60)
    print("  PREDICTIVE MAINTENANCE - MODEL TRAINING")
    print("=" * 60)

    X_train, X_test, y_train, y_test, _ = load_and_preprocess()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=15,
                                                      random_state=42),
    }

    results = {}
    print("\n{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 60)

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        results[name] = {"model": clf, "accuracy": acc, "f1": f1}
        print(f"{name:<22} {acc:>9.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f}")

    # -- Save best model (Random Forest) -------------------------------------
    best_model = results["Random Forest"]["model"]
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n[Training] [OK] Random Forest saved -> {MODEL_PATH}")
    print(f"[Training] [OK] Best F1 score: {results['Random Forest']['f1']:.4f}")
    print("=" * 60)
    return best_model


if __name__ == "__main__":
    train_and_compare()
