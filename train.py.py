"""
Train Cardio AI from the supplied Excel/CSV dataset and export model.onnx.

Expected input file beside this script:
    arrhythmia_dataset.xlsx
or:
    arrhythmia.csv

Required target:
    arrhythmia (binary: 0 or 1)

Feature order MUST match index.html's META array:
    qt_interval, t_wave_inversion, lf_hf_ratio, p_wave_amplitude,
    bmi, heart_rate, pr_interval, st_elevation

Run:
    pip install -r requirements.txt
    python train.py
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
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
CANDIDATES = [ROOT / "arrhythmia_dataset.xlsx", ROOT / "arrhythmia.csv"]
MODEL_DIR = ROOT / "models"
ONNX_PATH = ROOT / "model.onnx"


def load_dataset():
    path = next((p for p in CANDIDATES if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Dataset not found. Put arrhythmia_dataset.xlsx or arrhythmia.csv "
            "beside train.py. Do not upload private patient data to a public repo."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        frame = pd.read_csv(path)

    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    # patient_id and other unused columns are deliberately excluded.
    frame = frame[required].copy()
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()

    if frame.empty:
        raise ValueError("No complete numeric training rows remain.")
    if not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("'arrhythmia' must contain only 0 and 1.")
    if frame[TARGET].nunique() != 2:
        raise ValueError("Both classes (0 and 1) must be present.")
    return frame


def main():
    try:
        data = load_dataset()
    except Exception as exc:
        print(f"Dataset error: {exc}")
        return 1

    X = data[FEATURES].astype(np.float32)
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(
            y_test, pred, output_dict=True, zero_division=0
        ),
    }

    print(f"Rows used: {len(data)}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("Confusion matrix:")
    print(metrics["confusion_matrix"])

    try:
        import onnx
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print(
            "ONNX export packages are missing. Run: "
            "pip install -r requirements.txt"
        )
        return 1

    initial_types = [("float_input", FloatTensorType([None, len(FEATURES)]))]
    onnx_model = convert_sklearn(
        model, initial_types=initial_types, target_opset=15
    )
    onnx.checker.check_model(onnx_model)

    MODEL_DIR.mkdir(exist_ok=True)
    ONNX_PATH.write_bytes(onnx_model.SerializeToString())

    metadata = {
        "model": "HistGradientBoostingClassifier",
        "features_in_exact_order": FEATURES,
        "target": TARGET,
        "rows_used": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": metrics,
        "warning": (
            "Research/demo model only; not clinically validated and not "
            "intended for diagnosis or treatment decisions."
        ),
    }
    (MODEL_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Created: {ONNX_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
