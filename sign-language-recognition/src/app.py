"""Streamlit dashboard for the real-time ASL recognition system."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import streamlit as st

from src.predict import LandmarkPredictor, format_overlay_text, resolve_default_model_path
from src.speech import SpeechEngine
from src.word_builder import WordBuilder


st.set_page_config(
    page_title="Real-Time Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
)


@st.cache_resource

def load_predictor(model_path: str = "models/best_model.h5") -> LandmarkPredictor:
    return LandmarkPredictor(Path(model_path))


@st.cache_resource

def load_speech_engine() -> SpeechEngine:
    return SpeechEngine()


def initialize_state() -> None:
    if "builder" not in st.session_state:
        st.session_state.builder = WordBuilder()
    if "running" not in st.session_state:
        st.session_state.running = False
    if "latest_prediction" not in st.session_state:
        st.session_state.latest_prediction = None


initialize_state()

st.title("Real-Time Sign Language Recognition System")
st.caption("MediaPipe hand landmarks + TensorFlow model + text-to-speech")

with st.sidebar:
    st.header("Controls")
    default_model = str(resolve_default_model_path())
    model_path = st.text_input("Model path", value=default_model)
    camera_index = st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
    speak_enabled = st.toggle("Enable speech", value=True)
    st.divider()
    st.write("Shortcuts")
    st.write("- `Space`: commit current word")
    st.write("- `C`: clear sentence")
    st.write("- `D`: delete last character")
    st.write("- `Q`: stop webcam window")

col_left, col_right = st.columns([2, 1])

with col_right:
    st.subheader("Live Text")
    word_placeholder = st.empty()
    sentence_placeholder = st.empty()
    metrics_col1, metrics_col2 = st.columns(2)
    confidence_metric = metrics_col1.empty()
    detected_metric = metrics_col2.empty()
    action_col1, action_col2, action_col3 = st.columns(3)

    if action_col1.button("Speak", use_container_width=True):
        speech_engine = load_speech_engine()
        speech_engine.speak(st.session_state.builder.current_sentence or st.session_state.builder.current_word)

    if action_col2.button("Clear", use_container_width=True):
        st.session_state.builder.clear()

    if action_col3.button("Delete", use_container_width=True):
        st.session_state.builder.delete_last()

    st.markdown("---")
    st.info("For a full-screen OpenCV webcam loop, use `python main.py predict`. This Streamlit view is optimized for dashboarding and manual control.")

with col_left:
    frame_placeholder = st.empty()

    if st.button("Start / Refresh Dashboard", use_container_width=True):
        st.session_state.running = True

    if st.session_state.running:
        predictor = load_predictor(model_path)
        capture = cv2.VideoCapture(int(camera_index))

        if not capture.isOpened():
            st.error("Unable to open the selected webcam.")
        else:
            stop_button = st.button("Stop Camera", use_container_width=True)
            frame_count = 0
            while capture.isOpened() and not stop_button:
                success, frame = capture.read()
                if not success:
                    st.warning("Unable to read frame from camera.")
                    break

                frame = cv2.flip(frame, 1)
                annotated_frame, prediction = predictor.infer(frame)

                if prediction is not None:
                    state = st.session_state.builder.update(prediction.label, prediction.confidence)
                    st.session_state.latest_prediction = prediction
                else:
                    state = st.session_state.builder.snapshot()

                detected_text, confidence_text = format_overlay_text(st.session_state.latest_prediction)
                frame_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                word_placeholder.write(f"**Current Word:** {state['current_word'] or '-'}")
                sentence_placeholder.write(f"**Current Sentence:** {state['current_sentence'] or '-'}")
                confidence_metric.metric("Confidence", confidence_text.replace("Confidence: ", ""))
                detected_metric.metric("Detected", detected_text.replace("Detected: ", ""))

                frame_count += 1
                if frame_count % 5 == 0:
                    time.sleep(0.01)

                if stop_button:
                    break

            capture.release()

st.markdown("---")
st.subheader("Session State")
state_col1, state_col2 = st.columns(2)
state_col1.write(f"**Word:** {st.session_state.builder.current_word or '-'}")
state_col2.write(f"**Sentence:** {st.session_state.builder.current_sentence or '-'}")
