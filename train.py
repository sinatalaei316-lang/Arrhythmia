"""
Train the Cardio AI tabular model and export it as ONNX.

Expected input:
    arrhythmia.csv

Required columns:
    qt_interval
    t_wave_inversion
    lf_hf_ratio
    p_wave_amplitude
    bmi
    heart_rate
    pr_interval
    st_elevation
    arrhythmia   # binary target: 0 or 1

Run:
    python train.py

Important:
    This script creates a new model from the supplied dataset.
    Its metrics will depend on that dataset and are not guaranteed
    to match the illustrative metrics displayed in index.html.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURES = [
    "qt_interval",
    "t_wave_inversion",
    "lf_hf_ratio",
    "p_wave_amplitude",
    "bmi",
    "heart_rate",
    "pr_interval",
    "st_elevation",
]
TARGET = "arrhythmia"

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "arrhythmia.csv"
MODEL_DIR = ROOT / "models"
ONNX_PATH = ROOT / "model.onnx"


def main() -> int:
    if not DATA_PATH.exists():
        print(
            "Dataset not found: arrhythmia.csv\n"
            "Put your authorized training CSV beside train.py. "
            "It must contain the 8 feature columns and the "
            "'arrhythmia' target column."
        )
        return 1

    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        print("Missing required columns:", ", ".join(missing))
        return 1

    data = data[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    if data.empty:
        print("No usable rows remain after removing missing/invalid values.")
        return 1

    labels = set(data[TARGET].unique().tolist())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        print("'arrhythmia' must contain both binary labels 0 and 1.")
        return 1

    X = data[FEATURES].astype(np.float32)
    y = data[TARGET].astype(int)

    if y.value_counts().min() < 2:
        print("Each target class needs at least two records for stratified splitting.")
        return 1

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nEvaluation on held-out test data")
    print("--------------------------------")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, probabilities):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    # Export the trained estimator to ONNX for compatible inference runtimes.
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
        import onnx
    except ImportError as exc:
        print("ONNX export dependencies are missing:", exc)
        print("Install them with: pip install -r requirements.txt")
        return 1

    initial_types = [("float_input", FloatTensorType([None, len(FEATURES)]))]
    onnx_model = convert_sklearn(
        model,
        initial_types=initial_types,
        target_opset=15,
    )
    onnx.checker.check_model(onnx_model)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ONNX_PATH.write_bytes(onnx_model.SerializeToString())

    metadata = {
        "features": FEATURES,
        "target": TARGET,
        "model": "HistGradientBoostingClassifier",
        "random_state": 42,
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "note": "Metrics are dataset-dependent; this is not a clinically validated diagnostic model.",
    }
    (MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"\nONNX model saved to: {ONNX_PATH}")
    print(f"Training metadata saved to: {MODEL_DIR / 'training_metadata.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
