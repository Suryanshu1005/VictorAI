from __future__ import annotations

import asyncio
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from assistant.voice.audio_io import play_audio_interruptible

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)
DEFAULT_KOKORO_MODEL = Path("data/models/kokoro-v1.0.int8.onnx")
DEFAULT_KOKORO_VOICES = Path("data/models/voices-v1.0.bin")


def _split_sentences(
    text: str, *, max_single_chars: int = 280, min_chunk_chars: int = 120
) -> list[str]:
    """Keep short replies as one continuous TTS call; merge tiny fragments on longer replies."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_single_chars:
        return [cleaned]

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(raw_parts) <= 1:
        return [cleaned]

    chunks: list[str] = []
    current = raw_parts[0]
    for part in raw_parts[1:]:
        if len(current) < min_chunk_chars:
            current = f"{current} {part}"
        else:
            chunks.append(current)
            current = part
    chunks.append(current)
    return chunks


class TTSProvider(Protocol):
    """Text-to-speech provider interface."""

    def speak(self, text: str, stop_event: threading.Event | None = None) -> None: ...


def _decode_mp3_to_pcm(mp3_bytes: bytes, target_rate: int = 24000) -> tuple[object, int]:
    """Decode MP3 bytes to mono float32 PCM using PyAV (bundled with faster-whisper)."""
    import av
    import numpy as np

    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as container:
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=target_rate
        )
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32), target_rate
    return np.concatenate(chunks, axis=0).astype(np.float32), target_rate


def _parse_voice_spec(voice_spec: str) -> list[tuple[str, float]]:
    """Parse a single voice ('am_michael') or weighted blend ('am_michael:0.7,bm_george:0.3')."""
    parts = [p.strip() for p in voice_spec.split(",") if p.strip()]
    if not parts:
        return [("am_michael", 1.0)]

    parsed: list[tuple[str, float]] = []
    for part in parts:
        if ":" in part:
            name, raw_w = part.split(":", 1)
            try:
                weight = max(0.01, float(raw_w.strip()))
            except ValueError:
                weight = 1.0
            parsed.append((name.strip(), weight))
        else:
            parsed.append((part, 1.0))

    total = sum(w for _, w in parsed)
    return [(name, w / total) for name, w in parsed]


def _voice_to_lang(voice: str) -> str:
    primary_name = _parse_voice_spec(voice)[0][0]
    prefix = primary_name.strip().lower()[:2]
    if prefix in {"bf", "bm"}:
        return "en-gb"
    return "en-us"


class KokoroTTSProvider:
    """Fast, natural, 100% local neural TTS via kokoro-onnx (0 VRAM, CPU ONNX)."""

    def __init__(
        self,
        voice: str = "am_michael",
        speed: float = 1.05,
        model_path: Path = DEFAULT_KOKORO_MODEL,
        voices_path: Path = DEFAULT_KOKORO_VOICES,
        sentence_pause: float = 0.18,
        clause_pause: float = 0.07,
    ) -> None:
        self._voice_spec = voice
        self._speed = speed
        self._lang = _voice_to_lang(voice)
        self._model_path = model_path
        self._voices_path = voices_path
        self._sentence_pause = sentence_pause
        self._clause_pause = clause_pause
        self._kokoro: object | None = None
        self._resolved_voice: object | None = None
        self.last_ttfa_ms: int | None = None

    def _ensure_loaded(self) -> object:
        if self._kokoro is None:
            if not self._model_path.exists() or not self._voices_path.exists():
                raise FileNotFoundError(
                    f"Kokoro model files missing ({self._model_path}, {self._voices_path})."
                )
            from kokoro_onnx import Kokoro

            spec = _parse_voice_spec(self._voice_spec)
            label = (
                spec[0][0]
                if len(spec) == 1
                else " + ".join(f"{n}({round(w*100)}%)" for n, w in spec)
            )
            print(f"  [voice] Loading local Kokoro TTS model ({label})...")
            kokoro = Kokoro(str(self._model_path), str(self._voices_path))
            if len(spec) == 1:
                self._resolved_voice = spec[0][0]
            else:
                import numpy as np

                blend = None
                for name, weight in spec:
                    style = np.asarray(kokoro.get_voice_style(name), dtype=np.float32) * weight
                    blend = style if blend is None else blend + style
                self._resolved_voice = blend.astype(np.float32)  # type: ignore[union-attr]
            self._kokoro = kokoro
        return self._kokoro

    def preload(self) -> None:
        """Eagerly load and warm up Kokoro kernels so the first reply starts in ~500ms."""
        self._ensure_loaded()
        try:
            self._synthesize("Ok.")
        except Exception:
            pass

    def _synthesize(self, text: str) -> tuple[object, int]:
        kokoro = self._ensure_loaded()
        voice = self._resolved_voice if self._resolved_voice is not None else self._voice_spec
        return kokoro.create(  # type: ignore[attr-defined]
            text,
            voice=voice,
            speed=self._speed,
            lang=self._lang,
            sentence_pause=self._sentence_pause,
            clause_pause=self._clause_pause,
            trim=True,
        )

    def speak(self, text: str, stop_event: threading.Event | None = None) -> None:
        # Keep normal 1-2 sentence replies in one seamless call (prevents mid-sentence stalls
        # when a short chunk finishes playing before a longer next chunk finishes synthesizing).
        sentences = _split_sentences(text, max_single_chars=260, min_chunk_chars=120)
        if not sentences or (stop_event is not None and stop_event.is_set()):
            return

        started = time.monotonic()
        self.last_ttfa_ms = None

        if len(sentences) == 1:
            samples, rate = self._synthesize(sentences[0])
            self.last_ttfa_ms = round((time.monotonic() - started) * 1000)
            if stop_event is None or not stop_event.is_set():
                play_audio_interruptible(samples, rate, stop_event=stop_event)
            return

        # Pipeline locally: synthesize chunk N+1 on CPU while chunk N plays.
        with ThreadPoolExecutor(max_workers=1) as pool:
            next_future = pool.submit(self._synthesize, sentences[0])
            for idx in range(len(sentences)):
                if stop_event is not None and stop_event.is_set():
                    break
                samples, rate = next_future.result()
                if self.last_ttfa_ms is None:
                    self.last_ttfa_ms = round((time.monotonic() - started) * 1000)
                if idx + 1 < len(sentences):
                    next_future = pool.submit(self._synthesize, sentences[idx + 1])
                if stop_event is not None and stop_event.is_set():
                    break
                finished = play_audio_interruptible(samples, rate, stop_event=stop_event)
                if not finished:
                    break


class EdgeTTSProvider:
    """Natural neural voice via edge-tts with true streaming playback (0 VRAM)."""

    def __init__(self, voice: str = "en-US-AndrewMultilingualNeural", rate: str = "+6%") -> None:
        self._voice = voice
        self._rate = rate
        self.last_ttfa_ms: int | None = None

    async def _stream_to_speaker(
        self,
        text: str,
        stop_event: threading.Event | None,
        sample_rate: int = 24000,
    ) -> None:
        import av
        import edge_tts
        import numpy as np
        import sounddevice as sd

        started = time.monotonic()
        self.last_ttfa_ms = None
        codec = av.codec.CodecContext.create("mp3", "r")
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=sample_rate
        )
        communicate = edge_tts.Communicate(text, self._voice, rate=self._rate)

        with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
            def _write_frame(frame: av.AudioFrame) -> None:
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                    if arr.size == 0:
                        continue
                    if self.last_ttfa_ms is None:
                        self.last_ttfa_ms = round((time.monotonic() - started) * 1000)
                    # Write in small slices so barge-in stops within ~40ms.
                    step = 960  # 40ms @ 24kHz
                    for pos in range(0, arr.size, step):
                        if stop_event is not None and stop_event.is_set():
                            return
                        stream.write(arr[pos : pos + step].reshape(-1, 1))

            async for chunk in communicate.stream():
                if stop_event is not None and stop_event.is_set():
                    return
                if chunk.get("type") != "audio":
                    continue
                for packet in codec.parse(chunk["data"]):
                    if stop_event is not None and stop_event.is_set():
                        return
                    for frame in codec.decode(packet):
                        _write_frame(frame)
                        if stop_event is not None and stop_event.is_set():
                            return

            # Flush remaining buffered samples at EOF.
            if stop_event is None or not stop_event.is_set():
                for packet in codec.parse(None):
                    for frame in codec.decode(packet):
                        _write_frame(frame)

    def speak(self, text: str, stop_event: threading.Event | None = None) -> None:
        cleaned = text.strip()
        if not cleaned or (stop_event is not None and stop_event.is_set()):
            return
        asyncio.run(self._stream_to_speaker(cleaned, stop_event))


class Sapi5TTSProvider:
    """100% offline Windows built-in SAPI5 voice via pyttsx3."""

    def __init__(self, rate: int = 190) -> None:
        self._rate = rate

    def speak(self, text: str, stop_event: threading.Event | None = None) -> None:
        cleaned = text.strip()
        if not cleaned or (stop_event is not None and stop_event.is_set()):
            return

        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self._rate)
        done = threading.Event()

        def _run() -> None:
            try:
                engine.say(cleaned)
                engine.runAndWait()
            finally:
                done.set()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        while not done.wait(timeout=0.05):
            if stop_event is not None and stop_event.is_set():
                try:
                    engine.stop()
                except Exception:
                    pass
                break


class FallbackTTS:
    """Tries primary TTS provider and falls back to secondary TTS on errors."""

    def __init__(self, primary: TTSProvider, fallback: TTSProvider) -> None:
        self._primary = primary
        self._fallback = fallback
        self._last_used: TTSProvider = primary

    def preload(self) -> None:
        preload = getattr(self._primary, "preload", None)
        if callable(preload):
            try:
                preload()
            except Exception as exc:
                print(f"  [voice] Primary TTS preload failed ({type(exc).__name__}): {exc}")

    @property
    def last_ttfa_ms(self) -> int | None:
        return getattr(self._last_used, "last_ttfa_ms", None)

    @property
    def last_backend_name(self) -> str:
        inner = getattr(self._last_used, "last_backend_name", None)
        if isinstance(inner, str) and inner:
            return inner
        return type(self._last_used).__name__

    def speak(self, text: str, stop_event: threading.Event | None = None) -> None:
        try:
            self._last_used = self._primary
            self._primary.speak(text, stop_event=stop_event)
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                return
            print(
                f"  [voice] Primary TTS failed ({type(exc).__name__}: {exc}); using fallback voice."
            )
            self._last_used = self._fallback
            self._fallback.speak(text, stop_event=stop_event)


def build_tts_provider(
    provider: str = "kokoro",
    voice: str = "en-US-AndrewMultilingualNeural",
    rate: str = "+6%",
    kokoro_voice: str = "am_michael",
    kokoro_speed: float = 1.05,
) -> TTSProvider:
    offline = Sapi5TTSProvider()
    if provider == "sapi5":
        return offline
    if provider == "edge":
        return FallbackTTS(primary=EdgeTTSProvider(voice=voice, rate=rate), fallback=offline)
    # Default: fast local Kokoro ONNX -> Edge TTS -> Windows SAPI5
    edge_fallback = FallbackTTS(primary=EdgeTTSProvider(voice=voice, rate=rate), fallback=offline)
    return FallbackTTS(
        primary=KokoroTTSProvider(voice=kokoro_voice, speed=kokoro_speed),
        fallback=edge_fallback,
    )
