"""Image-based CNN training for ASL gesture classification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from src.preprocess import MODELS_DIR, REPORTS_DIR, preprocess_dataset


@dataclass
class TrainingResult:
    model_name: str
    model: keras.Model
    metrics: Dict[str, float]
    predictions: np.ndarray


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def build_cnn_model(input_shape: tuple[int, int, int], num_classes: int) -> keras.Model:
    """Build a small CNN suitable for the landmark drawing dataset."""

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.RandomZoom(0.05)(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="asl_landmark_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _save_metrics_report(metrics: Dict[str, float], history: keras.callbacks.History) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "training_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    history_path = REPORTS_DIR / "training_history.json"
    history_payload = {key: [float(value) for value in values] for key, values in history.history.items()}
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    import matplotlib.pyplot as plt

    epochs = range(1, len(history.history.get("loss", [])) + 1)
    if epochs:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history.history.get("accuracy", []), label="train")
        plt.plot(epochs, history.history.get("val_accuracy", []), label="val")
        plt.title("Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, history.history.get("loss", []), label="train")
        plt.plot(epochs, history.history.get("val_loss", []), label="val")
        plt.title("Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "training_history.png", dpi=200)
        plt.close()

    return metrics_path


def save_model_artifact(model: keras.Model, output_dir: Path = MODELS_DIR) -> Path:
    """Persist the best model artifact as a Keras H5 file."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "best_model.h5"
    model.save(output_path)
    return output_path


def train_and_select_best_model() -> tuple[TrainingResult, Dict[str, object]]:
    """Train the CNN and persist the best-performing model."""

    keras.utils.set_random_seed(42)

    x_train, x_test, y_train, y_test, label_encoder, artifacts = preprocess_dataset()
    model = build_cnn_model(x_train.shape[1:], len(label_encoder.classes_))

    class_weights_values = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weights = {int(label): float(weight) for label, weight in zip(np.unique(y_train), class_weights_values)}

    best_model_path = MODELS_DIR / "best_model.h5"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(best_model_path, monitor="val_accuracy", save_best_only=True, save_weights_only=False),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32,
        verbose=1,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    if best_model_path.exists():
        model = keras.models.load_model(best_model_path)
    else:
        best_model_path = save_model_artifact(model)

    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    metrics = _classification_metrics(y_test, predictions)
    metrics["best_val_accuracy"] = float(max(history.history.get("val_accuracy", [0.0])))

    _save_metrics_report(metrics, history)
    saved_model_path = save_model_artifact(model)

    print("Training complete.", flush=True)
    print(f"Saved artifact: {saved_model_path}", flush=True)
    print(f"Metrics: {metrics}", flush=True)

    result = TrainingResult("CNN", model, metrics, predictions)
    return result, {
        "artifacts": artifacts,
        "model_path": str(saved_model_path),
        "label_count": len(label_encoder.classes_),
    }


if __name__ == "__main__":
    train_and_select_best_model()
