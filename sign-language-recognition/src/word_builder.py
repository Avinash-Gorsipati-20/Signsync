"""Utilities for building words and sentences from frame-level predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import Optional


@dataclass
class WordBuilder:
    """Accumulate stable character predictions into words and sentences.

    The builder applies two de-duplication mechanisms:
    - a stability threshold, so transient predictions are ignored
    - a cooldown window, so the same character is not appended repeatedly
    """

    cooldown_seconds: float = 0.8
    stability_threshold: int = 5
    current_word: str = ""
    current_sentence: str = ""
    last_character: Optional[str] = None
    last_committed_character: Optional[str] = None
    last_append_time: float = field(default_factory=monotonic)
    pending_character: Optional[str] = None
    pending_count: int = 0
    awaiting_release: bool = False

    def update(self, character: str, confidence: float, timestamp: Optional[float] = None) -> dict:
        """Update the builder with a new predicted character.

        Returns a snapshot of the current word and sentence state.
        """

        timestamp = monotonic() if timestamp is None else timestamp
        normalized = self._normalize_character(character)

        if normalized is None:
            self.pending_character = None
            self.pending_count = 0
            self.awaiting_release = False
            return self.snapshot(confidence=confidence, detected_character=character)

        if normalized != self.last_committed_character:
            self.awaiting_release = False

        if normalized == self.pending_character:
            self.pending_count += 1
        else:
            self.pending_character = normalized
            self.pending_count = 1

        can_commit = self.pending_count >= self.stability_threshold
        cooldown_elapsed = (timestamp - self.last_append_time) >= self.cooldown_seconds
        is_blocked_repeat = self.awaiting_release and normalized == self.last_committed_character

        if can_commit and cooldown_elapsed and not is_blocked_repeat:
            if normalized == "space":
                self.add_space()
            elif normalized == "del":
                self.delete_last()
            elif normalized == "nothing":
                pass
            else:
                self.current_word += normalized
                self.last_character = normalized
                self.last_committed_character = normalized
                self.last_append_time = timestamp
                self.awaiting_release = True

            self.pending_count = 0
            self.pending_character = None

        return self.snapshot(confidence=confidence, detected_character=character)

    def add_space(self) -> None:
        """Commit the current word to the running sentence and clear the word."""

        if self.current_word:
            if self.current_sentence:
                self.current_sentence = f"{self.current_sentence} {self.current_word}"
            else:
                self.current_sentence = self.current_word
        self.current_word = ""
        self.last_character = None
        self.last_append_time = monotonic()

    def delete_last(self) -> None:
        """Delete the most recent character or sentence token."""

        if self.current_word:
            self.current_word = self.current_word[:-1]
        elif self.current_sentence:
            tokens = self.current_sentence.split()
            if tokens:
                tokens = tokens[:-1]
                self.current_sentence = " ".join(tokens)
        self.last_character = self.current_word[-1] if self.current_word else None
        self.last_append_time = monotonic()

    def clear(self) -> None:
        """Reset the entire builder state."""

        self.current_word = ""
        self.current_sentence = ""
        self.last_character = None
        self.last_committed_character = None
        self.pending_character = None
        self.pending_count = 0
        self.awaiting_release = False
        self.last_append_time = monotonic()

    def snapshot(self, confidence: float = 0.0, detected_character: Optional[str] = None) -> dict:
        """Return a serializable view of the current state."""

        sentence = self.current_sentence
        if self.current_word:
            sentence = f"{sentence} {self.current_word}".strip()

        return {
            "detected_character": detected_character,
            "confidence": confidence,
            "current_word": self.current_word,
            "current_sentence": sentence,
        }

    @staticmethod
    def _normalize_character(character: str) -> Optional[str]:
        if character is None:
            return None

        normalized = character.strip().lower()
        if not normalized:
            return None

        special_labels = {"space", "del", "nothing"}
        if normalized in special_labels:
            return normalized

        if len(normalized) == 1 and normalized.isalpha():
            return normalized.upper()

        if normalized.isalpha() and len(normalized) <= 5:
            return normalized.upper()

        return None
