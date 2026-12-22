from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol


class SpeechScorer(Protocol):
    """Returns speech probability in [0.0, 1.0] for one 16 kHz mono chunk."""

    def reset(self) -> None: ...

    def score(self, chunk: object) -> float: ...


class EnergyScorer:
    """Zero-dependency RMS energy fallback scorer (also used in unit tests)."""

    def __init__(self, threshold: float = 0.015) -> None:
        self._threshold = max(1e-4, threshold)

    def reset(self) -> None:
        pass

    def score(self, chunk: object) -> float:
        # Works with both numpy arrays and plain Python sequences.
        try:
            import numpy as np

            arr = np.asarray(chunk, dtype=np.float32)
            rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        except Exception:
            vals = list(chunk)  # type: ignore[arg-type]
            rms = math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else 0.0
        return min(1.0, rms / (self._threshold * 2.0))


class SileroOnnxScorer:
    """Lightweight Silero VAD runner using onnxruntime (no PyTorch dependency)."""

    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        import numpy as np
        import onnxruntime as ort

        self._np = np
        self._sample_rate = sample_rate
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._sr = np.array(sample_rate, dtype=np.int64)

    def reset(self) -> None:
        np = self._np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def score(self, chunk: object) -> float:
        np = self._np
        arr = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if "state" in self._input_names:
            # Silero VAD v5 ONNX expects a 64-sample rolling context prefix (total 576 samples).
            with_ctx = np.concatenate([self._context, arr], axis=1)
            self._context = with_ctx[:, -64:]
            ort_inputs = {"input": with_ctx, "state": self._state, "sr": self._sr}
            out, self._state = self._session.run(None, ort_inputs)
            return float(np.asarray(out).squeeze())
        # Silero VAD v4 ONNX signature
        ort_inputs = {"input": arr, "h": self._h, "c": self._c, "sr": self._sr}
        out, self._h, self._c = self._session.run(None, ort_inputs)
        return float(np.asarray(out).squeeze())


SILERO_ONNX_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)


def load_speech_scorer(
    model_path: Path = Path("data/models/silero_vad.onnx"),
    *,
    download_if_missing: bool = False,
) -> tuple[SpeechScorer, str]:
    """Return (scorer, backend_name), preferring Silero ONNX and falling back to RMS energy."""
    if not model_path.exists() and download_if_missing:
        try:
            import requests

            model_path.parent.mkdir(parents=True, exist_ok=True)
            resp = requests.get(SILERO_ONNX_URL, timeout=15)
            if resp.ok and len(resp.content) > 100_000:
                model_path.write_bytes(resp.content)
        except Exception:
            pass

    if model_path.exists():
        try:
            return SileroOnnxScorer(model_path), "silero-onnx"
        except Exception:
            pass

    return EnergyScorer(), "energy"


class EndOfSpeechDetector:
    """State machine that tells the recorder when the user has finished speaking."""

    def __init__(
        self,
        scorer: SpeechScorer,
        *,
        chunk_ms: int = 32,
        threshold: float = 0.75,
        min_speech_ms: int = 160,
        silence_ms: int = 900,
        initial_timeout_ms: int = 5000,
        max_record_ms: int = 15000,
    ) -> None:
        self._scorer = scorer
        self._chunk_ms = max(10, chunk_ms)
        self._threshold = threshold
        self._min_speech_ms = min_speech_ms
        self._silence_ms = silence_ms
        self._initial_timeout_ms = initial_timeout_ms
        self._max_record_ms = max_record_ms
        self.reset()

    def reset(self) -> None:
        self._scorer.reset()
        self.elapsed_ms = 0
        self.speech_ms = 0
        self.trailing_silence_ms = 0
        self.speech_started = False
        self.max_score = 0.0

    def feed(self, chunk: object) -> bool:
        """Process one audio chunk; return True when recording should stop."""
        self.elapsed_ms += self._chunk_ms
        score = self._scorer.score(chunk)
        if score > self.max_score:
            self.max_score = score
        is_speech = score >= self._threshold

        if is_speech:
            self.speech_ms += self._chunk_ms
            self.trailing_silence_ms = 0
            if self.speech_ms >= self._min_speech_ms:
                self.speech_started = True
        else:
            self.trailing_silence_ms += self._chunk_ms
            if not self.speech_started:
                # Ignore ultra-short clicks/coughs below min_speech_ms.
                self.speech_ms = 0

        if self.elapsed_ms >= self._max_record_ms:
            return True
        if self.speech_started and self.trailing_silence_ms >= self._silence_ms:
            return True
        if not self.speech_started and self.elapsed_ms >= self._initial_timeout_ms:
            return True
        return False
