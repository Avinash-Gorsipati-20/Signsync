"""Real-time webcam prediction for ASL landmark classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import joblib
import numpy as np
from tensorflow import keras

from src.preprocess import IMAGE_SIZE, MODELS_DIR
from src.hand_landmarker import create_hand_landmarker, draw_hand_landmarks, frame_to_mp_image
from src.sign_image import canonicalize_sign_image, render_landmarks_canvas
from src.speech import SpeechEngine
from src.word_builder import WordBuilder


@dataclass
class PredictionResult:
    label: str
    confidence: float
    probabilities: np.ndarray


def resolve_default_model_path() -> Path:
    """Choose the most appropriate model artifact available on disk."""

    preferred = MODELS_DIR / "best_model.h5"
    fallback = MODELS_DIR / "best_model.pkl"
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    return preferred


class LandmarkPredictor:
    """Extract MediaPipe hand landmarks and classify them with a trained model."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or resolve_default_model_path())
        self.model = self._load_model(self.model_path)
        self.label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
        self.hands = create_hand_landmarker(
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    @staticmethod
    def _load_model(model_path: Path) -> Any:
        if model_path.suffix.lower() in {".h5", ".keras"}:
            return keras.models.load_model(model_path)
        return joblib.load(model_path)

    @staticmethod
    def _prepare_model_input(hand_landmarks) -> np.ndarray:
        rendered = render_landmarks_canvas(hand_landmarks, canvas_size=400)
        canonical = canonicalize_sign_image(rendered, output_size=IMAGE_SIZE)
        return canonical.astype(np.float32)[np.newaxis, ...]

    def infer(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[PredictionResult]]:
        mp_image = frame_to_mp_image(frame_bgr)
        results = self.hands.detect(mp_image)

        prediction_result: Optional[PredictionResult] = None
        annotated_frame = frame_bgr.copy()

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            draw_hand_landmarks(annotated_frame, hand_landmarks)

            model_input = self._prepare_model_input(hand_landmarks)
            probabilities = self.model.predict(model_input, verbose=0)[0]

            class_index = int(np.argmax(probabilities))
            label = self.label_encoder.inverse_transform([class_index])[0]
            confidence = float(probabilities[class_index])
            prediction_result = PredictionResult(label=label, confidence=confidence, probabilities=probabilities)

        return annotated_frame, prediction_result


def format_overlay_text(prediction: Optional[PredictionResult]) -> Tuple[str, str]:
    if prediction is None:
        return "Detected: None", "Confidence: 0.0%"
    return f"Detected: {prediction.label}", f"Confidence: {prediction.confidence * 100:.1f}%"


def run_webcam(camera_index: int = 0, speak_predictions: bool = False) -> None:
    predictor = LandmarkPredictor()
    builder = WordBuilder()
    speaker = SpeechEngine() if speak_predictions else None

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open webcam at index {camera_index}.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            annotated_frame, prediction = predictor.infer(frame)

            if prediction is not None:
                state = builder.update(prediction.label, prediction.confidence)
                detected_text, confidence_text = format_overlay_text(prediction)
                if speaker is not None and prediction.confidence >= 0.85:
                    speaker.speak(state["detected_character"] or prediction.label)
            else:
                state = builder.snapshot()
                detected_text, confidence_text = "Detected: None", "Confidence: 0.0%"

            cv2.rectangle(annotated_frame, (20, 20), (620, 160), (0, 0, 0), -1)
            cv2.putText(annotated_frame, detected_text, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, confidence_text, (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f"Word: {state['current_word']}", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            cv2.imshow("Real-Time Sign Language Recognition", annotated_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                builder.add_space()
            if key == ord("c"):
                builder.clear()
            if key == ord("d"):
                builder.delete_last()
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if speaker is not None:
            speaker.stop()


if __name__ == "__main__":
    run_webcam()
