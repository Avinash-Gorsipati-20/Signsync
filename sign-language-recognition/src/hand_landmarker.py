"""Shared MediaPipe Hand Landmarker helpers."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"


def ensure_hand_landmarker_model(model_path: Optional[Path] = None) -> Path:
    """Ensure the official Hand Landmarker task bundle exists locally."""

    path = Path(model_path or HAND_LANDMARKER_MODEL_PATH)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".download")
    print(f"Downloading Hand Landmarker model to {path}...", flush=True)

    try:
        with urllib.request.urlopen(HAND_LANDMARKER_MODEL_URL) as response, temp_path.open("wb") as target:
            shutil.copyfileobj(response, target)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return path


def create_hand_landmarker(
    running_mode: vision.RunningMode = vision.RunningMode.IMAGE,
    *,
    num_hands: int = 1,
    min_hand_detection_confidence: float = 0.5,
    min_hand_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    result_callback: Optional[Callable[[vision.HandLandmarkerResult, mp.Image, int], None]] = None,
    model_path: Optional[Path] = None,
) -> vision.HandLandmarker:
    """Create a configured Hand Landmarker instance."""

    if running_mode == vision.RunningMode.LIVE_STREAM and result_callback is None:
        raise ValueError("result_callback is required when running_mode is LIVE_STREAM.")

    base_options = python.BaseOptions(model_asset_path=str(ensure_hand_landmarker_model(model_path)))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_hands=num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        result_callback=result_callback,
    )
    return vision.HandLandmarker.create_from_options(options)


def frame_to_mp_image(frame_bgr):
    """Convert an OpenCV BGR frame into a MediaPipe SRGB image."""

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)


def landmarks_to_feature_vector(hand_landmarks) -> list[float]:
    """Flatten a hand landmark list into the 63-feature landmark vector."""

    coordinates: list[float] = []
    for landmark in hand_landmarks:
        coordinates.extend([float(landmark.x), float(landmark.y), float(landmark.z)])
    return coordinates


def draw_hand_landmarks(frame_bgr, hand_landmarks, *, point_color=(37, 214, 200), line_color=(124, 199, 255)):
    """Overlay hand landmarks and connections on a BGR frame."""

    height, width = frame_bgr.shape[:2]
    points: list[tuple[int, int]] = []

    for landmark in hand_landmarks:
        x = max(0, min(width - 1, int(landmark.x * width)))
        y = max(0, min(height - 1, int(landmark.y * height)))
        points.append((x, y))

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start = points[connection.start]
        end = points[connection.end]
        cv2.line(frame_bgr, start, end, line_color, 2, cv2.LINE_AA)

    for x, y in points:
        cv2.circle(frame_bgr, (x, y), 4, point_color, -1, cv2.LINE_AA)

    return frame_bgr
