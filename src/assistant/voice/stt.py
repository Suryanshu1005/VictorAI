from __future__ import annotations

import os
from typing import Protocol


class STTProvider(Protocol):
    """Speech-to-text provider interface."""

    def transcribe(self, audio: object, sample_rate: int = 16000) -> str: ...


class FasterWhisperSTT:
    """Local offline STT using faster-whisper (defaults to base.en int8 on CPU = 0 VRAM)."""

    def __init__(
        self,
        model_name: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        *,
        assistant_name: str = "Victor",
        wake_phrases: tuple[str, ...] = (),
        beam_size: int = 3,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._compute_type = compute_type
        self._beam_size = max(1, beam_size)
        phrase_hint = (
            ", ".join(p.title() for p in wake_phrases)
            if wake_phrases
            else f"Hey {assistant_name}, OK {assistant_name}"
        )
        self._initial_prompt = (
            f"{phrase_hint}. {assistant_name}, open Chrome, VS Code, Notepad, Settings, "
            "Sticky Notes, Spotify, File Explorer, Calculator, Task Manager, GitHub. "
            "Check CPU, RAM, disk, battery, processes, subprocesses, C drive, Downloads, AppData, "
            "volume, mute, unmute, play, pause, next track, clipboard, minimize, maximize, "
            "lock PC, save a note."
        )
        self._model: object | None = None

    def _ensure_loaded(self) -> object:
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from faster_whisper import WhisperModel

            print(
                f"  [voice] Loading Whisper model '{self._model_name}' "
                f"({self._device}/{self._compute_type})..."
            )
            self._model = WhisperModel(
                self._model_name,
                device=self._device,
                compute_type=self._compute_type,
                cpu_threads=min(8, max(1, os.cpu_count() or 4)),
            )
        return self._model

    def preload(self) -> None:
        """Eagerly load the model at startup so the first voice command is snappy."""
        self._ensure_loaded()

    def transcribe(self, audio: object, sample_rate: int = 16000) -> str:
        import numpy as np

        model = self._ensure_loaded()
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""

        # Pad 150ms of trailing silence so Whisper doesn't clip final syllables (e.g. "Victor").
        pad = np.zeros(int(sample_rate * 0.15), dtype=np.float32)
        samples = np.concatenate([samples, pad])

        segments, _ = model.transcribe(  # type: ignore[attr-defined]
            samples,
            beam_size=self._beam_size,
            best_of=self._beam_size,
            initial_prompt=self._initial_prompt,
            vad_filter=False,  # Silero VAD already trimmed silence during capture.
            without_timestamps=True,
            condition_on_previous_text=False,
            language="en" if self._model_name.endswith(".en") else None,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
