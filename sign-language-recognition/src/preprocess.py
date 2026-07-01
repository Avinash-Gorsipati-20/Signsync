"""Data loading, preprocessing, and artifact generation for ASL gesture images."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.sign_image import canonicalize_sign_image

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "dataset" / "asl_gesture_images.csv"
RAW_IMAGE_DATASET_DIR = ROOT_DIR.parent / "Data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
IMAGE_SIZE = 128
LABEL_COLUMN = "label"


@dataclass
class PreprocessArtifacts:
    image_size: int
    label_column: str
    classes_: List[str]
    train_shape: Tuple[int, ...]
    test_shape: Tuple[int, ...]
    summary: Dict[str, object]


def load_dataset(image_root: Optional[Path] = None) -> pd.DataFrame:
    """Build a tabular index of the gesture images on disk."""

    image_root = Path(image_root or RAW_IMAGE_DATASET_DIR)
    if not image_root.exists():
        raise FileNotFoundError(f"Raw image dataset not found at {image_root}.")

    rows: List[Dict[str, str]] = []
    image_paths = sorted(
        [path for path in image_root.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    for image_path in image_paths:
        rows.append({"path": str(image_path), LABEL_COLUMN: image_path.parent.name})

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        raise FileNotFoundError(f"No image files found under {image_root}.")
    return dataframe


def summarize_dataset(dataframe: pd.DataFrame, label_column: str) -> Dict[str, object]:
    """Return a compact summary for reports and logging."""

    return {
        "shape": dataframe.shape,
        "columns": dataframe.columns.tolist(),
        "missing_values": dataframe.isna().sum().to_dict(),
        "class_distribution": dataframe[label_column].value_counts(dropna=False).to_dict(),
        "num_classes": int(dataframe[label_column].nunique()),
        "num_images": int(len(dataframe)),
        "image_size": IMAGE_SIZE,
    }


def plot_label_distribution(dataframe: pd.DataFrame, label_column: str, output_path: Optional[Path] = None) -> Path:
    """Save a label distribution plot to the reports directory."""

    import matplotlib.pyplot as plt

    output_path = Path(output_path or (REPORTS_DIR / "label_distribution.png"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = dataframe[label_column].value_counts().sort_index()
    plt.figure(figsize=(12, 6))
    counts.plot(kind="bar", color="#0b7285")
    plt.title("Label Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def _load_and_process_image(image_path: Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Unable to read image at {image_path}.")
    return canonicalize_sign_image(image_bgr, output_size=image_size)


def preprocess_dataset(
    image_root: Optional[Path] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder, PreprocessArtifacts]:
    """Load gesture images, normalize them, and split into train/test sets."""

    dataframe = load_dataset(image_root)

    images: List[np.ndarray] = []
    labels: List[str] = []
    total_images = len(dataframe)

    for index, row in enumerate(dataframe.itertuples(index=False), start=1):
        try:
            processed = _load_and_process_image(Path(row.path), IMAGE_SIZE)
        except Exception as exc:
            print(f"Skipping {row.path}: {exc}", flush=True)
            continue

        images.append(processed)
        labels.append(str(getattr(row, LABEL_COLUMN)))

        if index % 250 == 0 or index == total_images:
            print(f"Prepared {index}/{total_images} images", flush=True)

    if not images:
        raise RuntimeError("No gesture images could be processed from the dataset.")

    x = np.stack(images, axis=0).astype(np.uint8)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

    summary = summarize_dataset(dataframe, LABEL_COLUMN)
    artifacts = PreprocessArtifacts(
        image_size=IMAGE_SIZE,
        label_column=LABEL_COLUMN,
        classes_=label_encoder.classes_.tolist(),
        train_shape=x_train.shape,
        test_shape=x_test.shape,
        summary=summary,
    )
    return x_train, x_test, y_train, y_test, label_encoder, artifacts


def save_summary(summary: Dict[str, object], output_path: Optional[Path] = None) -> Path:
    """Persist the preprocessing summary as a small CSV and JSON pair."""

    output_path = Path(output_path or (REPORTS_DIR / "dataset_summary.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [{"metric": key, "value": str(value)} for key, value in summary.items()]
    pd.DataFrame(rows).to_csv(output_path, index=False)
    output_path.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    """CLI-friendly preprocessing entry point."""

    x_train, x_test, y_train, y_test, label_encoder, artifacts = preprocess_dataset()
    dataframe = load_dataset()
    plot_label_distribution(dataframe, artifacts.label_column)
    save_summary(artifacts.summary)
    print("Preprocessing complete.", flush=True)
    print(f"Train shape: {x_train.shape}", flush=True)
    print(f"Test shape: {x_test.shape}", flush=True)
    print(f"Classes: {label_encoder.classes_.tolist()}", flush=True)


if __name__ == "__main__":
    main()
