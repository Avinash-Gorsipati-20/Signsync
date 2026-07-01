"""Image preprocessing and rendering helpers for ASL gesture classification."""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np
from mediapipe.tasks.python import vision


def _pad_to_square(image: np.ndarray, fill_value: int = 255) -> np.ndarray:
    """Pad a 2D image to a centered square."""

    height, width = image.shape[:2]
    size = max(height, width)
    if image.ndim == 2:
        square = np.full((size, size), fill_value, dtype=image.dtype)
    else:
        square = np.full((size, size, image.shape[2]), fill_value, dtype=image.dtype)

    y_offset = (size - height) // 2
    x_offset = (size - width) // 2
    square[y_offset : y_offset + height, x_offset : x_offset + width] = image
    return square


def canonicalize_sign_image(image_bgr: np.ndarray, output_size: int = 128, margin_ratio: float = 0.18) -> np.ndarray:
    """Crop, center, and resize a landmark drawing to a canonical grayscale tensor."""

    if image_bgr.ndim == 3:
        grayscale = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        grayscale = image_bgr.copy()

    mask = grayscale < 245
    if not np.any(mask):
        blank = np.full((output_size, output_size), 255, dtype=np.uint8)
        return blank[..., np.newaxis]

    ys, xs = np.where(mask)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    width = x_max - x_min + 1
    height = y_max - y_min + 1
    margin = int(max(width, height) * margin_ratio)

    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(grayscale.shape[1] - 1, x_max + margin)
    y_max = min(grayscale.shape[0] - 1, y_max + margin)

    crop = grayscale[y_min : y_max + 1, x_min : x_max + 1]
    square = _pad_to_square(crop, fill_value=255)
    resized = cv2.resize(square, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return resized[..., np.newaxis]


def _normalize_landmark_points(points: np.ndarray, canvas_size: int, margin_ratio: float) -> np.ndarray:
    """Map normalized landmarks into a centered square drawing canvas."""

    if points.size == 0:
        return points

    x_values = points[:, 0]
    y_values = points[:, 1]
    x_min, x_max = float(x_values.min()), float(x_values.max())
    y_min, y_max = float(y_values.min()), float(y_values.max())

    span_x = max(x_max - x_min, 1e-6)
    span_y = max(y_max - y_min, 1e-6)
    span = max(span_x, span_y) * (1.0 + (2.0 * margin_ratio))
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0

    scaled = np.empty_like(points, dtype=np.float32)
    scaled[:, 0] = ((points[:, 0] - center_x) / span + 0.5) * (canvas_size - 1)
    scaled[:, 1] = ((points[:, 1] - center_y) / span + 0.5) * (canvas_size - 1)
    return scaled


def render_landmarks_canvas(
    hand_landmarks: Sequence[object],
    canvas_size: int = 400,
    *,
    margin_ratio: float = 0.18,
    line_color: tuple[int, int, int] = (0, 255, 0),
    point_color: tuple[int, int, int] = (0, 255, 0),
    line_thickness: int = 4,
    point_radius: int = 4,
) -> np.ndarray:
    """Render hand landmarks into a white canvas that matches the dataset style."""

    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    if not hand_landmarks:
        return canvas

    points = np.asarray([(float(landmark.x), float(landmark.y)) for landmark in hand_landmarks], dtype=np.float32)
    if points.shape[0] != 21:
        return canvas

    points = _normalize_landmark_points(points, canvas_size, margin_ratio)
    points = np.clip(np.round(points).astype(int), 0, canvas_size - 1)

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start = tuple(points[connection.start])
        end = tuple(points[connection.end])
        cv2.line(canvas, start, end, line_color, line_thickness, cv2.LINE_AA)

    for x, y in points:
        cv2.circle(canvas, (int(x), int(y)), point_radius, point_color, -1, cv2.LINE_AA)

    return canvas
