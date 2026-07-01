"""Text-to-speech helpers for the sign language application."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional


try:
    import pyttsx3
except ImportError:  # pragma: no cover - handled gracefully at runtime
    pyttsx3 = None


@dataclass
class SpeechEngine:
    """Small wrapper around pyttsx3 with defensive error handling."""

    rate: int = 165
    volume: float = 1.0
    _engine: Optional[object] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if pyttsx3 is None:
            return

        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
        except Exception:
            self._engine = None

    def speak(self, text: str) -> None:
        """Speak the provided text in a background thread when possible."""

        if not text.strip() or self._engine is None:
            return

        def _run() -> None:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception:
                pass

        threading.Thread(target=_run, daemon=True).start()

    def stop(self) -> None:
        """Stop any active speech if the backend is available."""

        if self._engine is None:
            return

        try:
            self._engine.stop()
        except Exception:
            pass
