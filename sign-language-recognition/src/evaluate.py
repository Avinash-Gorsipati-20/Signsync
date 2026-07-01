"""Evaluation utilities for the ASL gesture CNN."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tensorflow import keras

from src.preprocess import MODELS_DIR, REPORTS_DIR, preprocess_dataset


def load_model_artifact(model_path: Path) -> Any:
    """Load a saved Keras model artifact."""

    return keras.models.load_model(model_path)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path | None = None) -> Path:
    output_path = Path(output_path or (REPORTS_DIR / "confusion_matrix.png"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(matrix, annot=False, cmap="Blues", cbar=True)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_class_performance(report: Dict[str, Dict[str, float]], output_path: Path | None = None) -> Path:
    output_path = Path(output_path or (REPORTS_DIR / "class_performance.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    performance_rows = []
    for label, metrics in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        if isinstance(metrics, dict):
            performance_rows.append({"class": label, **metrics})

    pd.DataFrame(performance_rows).to_csv(output_path, index=False)
    return output_path


def evaluate_selected_model(model_path: Path | None = None) -> Dict[str, Any]:
    """Evaluate the saved CNN on the holdout test set."""

    x_train, x_test, y_train, y_test, label_encoder, artifacts = preprocess_dataset()
    model_path = Path(model_path or (MODELS_DIR / "best_model.h5"))
    model = load_model_artifact(model_path)

    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
    }

    report = classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    save_confusion_matrix(y_test, predictions)
    save_class_performance(report)

    return {
        "metrics": metrics,
        "classification_report": report,
        "test_shape": x_test.shape,
        "model_path": str(model_path),
    }


def evaluate_all_models() -> Dict[str, Any]:
    """Compatibility wrapper that evaluates the saved model."""

    return evaluate_selected_model()


if __name__ == "__main__":
    summary = evaluate_selected_model()
    print(summary["metrics"])
