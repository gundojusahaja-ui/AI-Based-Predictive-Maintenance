"""
main.py
───────
Unified Entry Point for AI-Based Predictive Maintenance System.

Usage:
  python main.py             # Runs interactive demo prediction & displays console output
  python main.py --predict   # Interactive prediction prompt in console
  python main.py --batch     # Runs batch predictions on test_100_records.csv
  python main.py --train     # Retrains and compares all models
  python main.py --eval      # Evaluates the saved Random Forest model
  python main.py --web       # Starts the Flask Web Application
"""

import sys
import os

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from prediction import predict_single, predict_batch_from_csv
from train_model import train_and_compare
from evaluate_model import evaluate


def run_demo_predictions():
    print("\n" + "=" * 65)
    print("      AI-BASED PREDICTIVE MAINTENANCE - CONSOLE OUTPUT")
    print("=" * 65)

    cases = [
        {
            "title": "Case 1: Normal Machine Operation",
            "data": {
                "type": "M",
                "air_temp": 298.1,
                "process_temp": 308.6,
                "rot_speed": 1551,
                "torque": 42.8,
                "tool_wear": 15,
            }
        },
        {
            "title": "Case 2: Overstrain Warning Condition",
            "data": {
                "type": "H",
                "air_temp": 302.5,
                "process_temp": 311.0,
                "rot_speed": 1250,
                "torque": 68.0,
                "tool_wear": 190,
            }
        },
        {
            "title": "Case 3: Critical Tool Wear / Failure Condition",
            "data": {
                "type": "L",
                "air_temp": 304.0,
                "process_temp": 313.5,
                "rot_speed": 2600,
                "torque": 75.0,
                "tool_wear": 235,
            }
        },
    ]

    for i, item in enumerate(cases, 1):
        d = item["data"]
        print(f"\n[{i}] {item['title']}")
        print(f"    Inputs  : Type={d['type']}, AirTemp={d['air_temp']}K, ProcTemp={d['process_temp']}K, Speed={d['rot_speed']}rpm, Torque={d['torque']}Nm, ToolWear={d['tool_wear']}min")
        
        result = predict_single(d)
        
        status_symbol = "[OK]" if result["label"] == "Normal" else ("[WARNING]" if result["label"] == "Warning" else "[CRITICAL]")
        print(f"    Status  : {status_symbol} {result['label'].upper()}")
        print(f"    Failure Prob : {result['probability']:.2f}%")
        print(f"    Failure Type : {result['failure_type']}")
        print(f"    Action Plan  : {result['recommendation']}")

    print("\n" + "=" * 65)
    print("  To run the full Interactive Web UI:")
    print("  >> python app.py")
    print("  Then open: http://127.0.0.1:5000")
    print("=" * 65 + "\n")


def run_batch_mode():
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test_100_records.csv")
    print(f"\nRunning batch predictions on: {csv_path} ...\n")
    df = predict_batch_from_csv(csv_path)
    print(df[["Type", "Air temperature [K]", "Torque [Nm]", "Tool wear [min]", "Prediction_Label", "Failure_Probability_%"]].head(15))
    print("\nBatch Summary:")
    print(df["Prediction_Label"].value_counts())


def main():
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ["--web", "-w"]:
            import subprocess
            subprocess.run([sys.executable, "app.py"])
        elif arg in ["--batch", "-b"]:
            run_batch_mode()
        elif arg in ["--train", "-t"]:
            train_and_compare()
        elif arg in ["--eval", "-e"]:
            evaluate()
        else:
            run_demo_predictions()
    else:
        run_demo_predictions()


if __name__ == "__main__":
    main()
