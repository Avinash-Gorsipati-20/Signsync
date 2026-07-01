"""Top-level entrypoint for the sign language recognition project."""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"

_PREDICTOR: object | None = None
_PREDICTOR_LOCK = threading.Lock()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-Time Sign Language Recognition System")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("preprocess", help="Run preprocessing and artifact generation")
    subparsers.add_parser("train", help="Train and compare candidate models")
    subparsers.add_parser("evaluate", help="Evaluate the saved best model")

    predict_parser = subparsers.add_parser("predict", help="Run the OpenCV webcam loop")
    predict_parser.add_argument("--camera-index", type=int, default=0)
    predict_parser.add_argument("--speak", action="store_true")

    subparsers.add_parser("streamlit", help="Run the Streamlit dashboard")
    web_parser = subparsers.add_parser("web", help="Serve the live HTML/CSS/JS dashboard")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=8000)
    return parser


def _artifact_paths() -> dict[str, Path]:
    model_h5 = MODELS_DIR / "best_model.h5"
    model_pkl = MODELS_DIR / "best_model.pkl"
    encoder_path = MODELS_DIR / "label_encoder.pkl"

    model_path = model_h5 if model_h5.exists() else model_pkl if model_pkl.exists() else None
    return {
        "model_path": model_path,
        "encoder_path": encoder_path,
    }


def _prediction_status() -> dict[str, object]:
    paths = _artifact_paths()
    missing: list[str] = []

    if paths["model_path"] is None:
        missing.append("best_model.h5 or best_model.pkl")
    if not paths["encoder_path"].exists():
        missing.append("label_encoder.pkl")

    model_ready = not missing
    message = (
        "Prediction runtime is ready."
        if model_ready
        else "Missing artifacts: " + ", ".join(missing) + ". Run `python main.py preprocess` and `python main.py train`."
    )

    return {
        "ok": model_ready,
        "model_ready": model_ready,
        "message": message,
        "model_path": str(paths["model_path"]) if paths["model_path"] is not None else None,
        "missing": missing,
        "web_root": str(PROJECT_ROOT / "frontend"),
    }


def _send_json(handler: SimpleHTTPRequestHandler, status_code: int, payload: dict[str, object]) -> None:
    body = json.dumps(payload, indent=2).encode("utf-8")
    handler.send_response(status_code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _load_predictor() -> object:
    global _PREDICTOR

    if _PREDICTOR is not None:
        return _PREDICTOR

    status = _prediction_status()
    if not status["model_ready"]:
        raise FileNotFoundError(status["message"])

    with _PREDICTOR_LOCK:
        if _PREDICTOR is not None:
            return _PREDICTOR

        from src.predict import LandmarkPredictor, resolve_default_model_path

        _PREDICTOR = LandmarkPredictor(resolve_default_model_path())
        return _PREDICTOR


class FrontendHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

    def do_GET(self) -> None:  # type: ignore[override]
        parsed = urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            self.send_response(302)
            self.send_header("Location", "/frontend/index.html")
            self.end_headers()
            return

        if path == "/api/status":
            _send_json(self, 200, _prediction_status())
            return

        super().do_GET()

    def do_POST(self) -> None:  # type: ignore[override]
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/predict-frame":
            self._handle_predict_frame()
            return

        self.send_error(404, "Unknown endpoint")

    def _handle_predict_frame(self) -> None:
        status = _prediction_status()
        if not status["model_ready"]:
            _send_json(
                self,
                503,
                {
                    "ok": False,
                    "error": status["message"],
                    "model_ready": False,
                },
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = 0

        if content_length <= 0:
            _send_json(self, 400, {"ok": False, "error": "Empty frame payload."})
            return

        raw_bytes = self.rfile.read(content_length)
        if not raw_bytes:
            _send_json(self, 400, {"ok": False, "error": "Frame payload could not be read."})
            return

        import cv2
        import numpy as np

        frame = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            _send_json(self, 400, {"ok": False, "error": "Unable to decode image frame."})
            return

        started = perf_counter()
        try:
            predictor = _load_predictor()
            with _PREDICTOR_LOCK:
                _, prediction = predictor.infer(frame)
        except Exception as exc:  # pragma: no cover - defensive runtime path
            _send_json(
                self,
                500,
                {
                    "ok": False,
                    "error": f"Prediction failed: {exc}",
                },
            )
            return

        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)

        if prediction is None:
            _send_json(
                self,
                200,
                {
                    "ok": True,
                    "detected": False,
                    "label": None,
                    "confidence": 0.0,
                    "top_candidates": [],
                    "processing_ms": elapsed_ms,
                },
            )
            return

        labels = predictor.label_encoder.classes_.tolist()
        probabilities = prediction.probabilities.tolist()
        ranked = sorted(enumerate(probabilities), key=lambda item: item[1], reverse=True)[:5]

        _send_json(
            self,
            200,
            {
                "ok": True,
                "detected": True,
                "label": prediction.label,
                "confidence": prediction.confidence,
                "top_candidates": [
                    {"label": labels[index], "confidence": float(score)}
                    for index, score in ranked
                ],
                "processing_ms": elapsed_ms,
            },
        )


def run_static_web_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    web_root = PROJECT_ROOT / "frontend"
    if not web_root.exists():
        raise FileNotFoundError(f"Frontend folder not found: {web_root}")

    server = ThreadingHTTPServer((host, port), FrontendHandler)
    print(f"Serving live dashboard at http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping web server...")
    finally:
        server.server_close()


def main() -> None:
    parser = build_parser()
    args = parser.parse_args() if len(sys.argv) > 1 else parser.parse_args(["web"])

    if args.command == "preprocess":
        from src.preprocess import main as preprocess_main

        preprocess_main()
    elif args.command == "train":
        from src.train import train_and_select_best_model

        train_and_select_best_model()
    elif args.command == "evaluate":
        from src.evaluate import evaluate_selected_model

        summary = evaluate_selected_model()
        print(summary)
    elif args.command == "predict":
        from src.predict import run_webcam

        run_webcam(camera_index=args.camera_index, speak_predictions=args.speak)
    elif args.command == "streamlit":
        import streamlit.web.cli as stcli

        sys.argv = ["streamlit", "run", str(PROJECT_ROOT / "src" / "app.py")]
        sys.exit(stcli.main())
    elif args.command == "web":
        run_static_web_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
