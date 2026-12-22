from __future__ import annotations

import io
import queue
import threading
import wave
from collections.abc import Callable
from typing import Literal

from assistant.voice.vad import EndOfSpeechDetector


def list_input_devices() -> list[dict[str, object]]:
    """Return available microphone input devices via PortAudio/sounddevice."""
    import sounddevice as sd

    devices: list[dict[str, object]] = []
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            devices.append(
                {
                    "index": idx,
                    "name": dev.get("name", f"Device {idx}"),
                    "channels": dev.get("max_input_channels", 1),
                    "default": idx == default_in,
                }
            )
    return devices


def resolve_input_device(
    mic_index: int | None = None,
    mic_name: str = "",
) -> tuple[int | None, str]:
    """Resolve input mic index (explicit index > name substring > system default)."""
    if mic_index is not None:
        return mic_index, f"index {mic_index}"

    needle = mic_name.strip().lower()
    if not needle:
        return None, "system default"

    try:
        mics = list_input_devices()
    except Exception:
        return None, "system default"

    for mic in mics:
        name = str(mic["name"])
        if needle in name.lower():
            return int(mic["index"]), f"[{mic['index']}] {name}"

    return None, f"system default (no mic matched '{mic_name}')"


def play_chime(kind: Literal["listen", "done", "cancel"], sample_rate: int = 24000) -> None:
    """Play a soft synthesized feedback beep (zero audio assets needed)."""
    try:
        import numpy as np
        import sounddevice as sd

        tones: dict[str, tuple[float, float, float]] = {
            "listen": (660.0, 0.08, 0.12),
            "done": (440.0, 0.07, 0.09),
            "cancel": (280.0, 0.12, 0.12),
        }
        freq, duration, gain = tones[kind]
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        env = np.hanning(len(t))
        wave = (np.sin(2 * np.pi * freq * t) * env * gain).astype(np.float32)
        sd.play(wave, samplerate=sample_rate, blocking=True)
    except Exception:
        pass


def _collect_utterance(
    read_chunk: Callable[[], object | None],
    detector: EndOfSpeechDetector,
    *,
    stop_event: threading.Event | None = None,
    quiet: bool = False,
    pre_roll_frames: int = 10,
) -> object | None:
    """Feed chunks into `detector` until end-of-speech, trimming excess leading silence."""
    import numpy as np

    detector.reset()
    frames: list[np.ndarray] = []
    peak = 0.0
    speech_start_idx: int | None = None

    while True:
        if stop_event is not None and stop_event.is_set():
            return None
        raw = read_chunk()
        if raw is None:
            continue
        mono = np.asarray(raw, dtype=np.float32).reshape(-1)
        chunk_peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if chunk_peak > peak:
            peak = chunk_peak
        frames.append(mono)
        prev_speech_ms = detector.speech_ms
        done = detector.feed(mono)
        if not detector.speech_started:
            if prev_speech_ms == 0 and detector.speech_ms > 0:
                speech_start_idx = len(frames) - 1
            elif detector.speech_ms == 0:
                speech_start_idx = None
        elif speech_start_idx is None:
            speech_start_idx = len(frames) - 1
        if done:
            break

    if not detector.speech_started or not frames:
        if not quiet:
            print(
                f"  [voice] Mic stats: peak={peak:.4f}, max_vad={detector.max_score:.2f} "
                "(if peak < 0.01, check mute or pass --mic <index>)"
            )
        return None
    if speech_start_idx is not None:
        start_idx = max(0, speech_start_idx - pre_roll_frames)
        frames = frames[start_idx:]
    return np.concatenate(frames, axis=0)


class ContinuousMicStream:
    """Keeps one PortAudio InputStream open so STT never leaves the mic deaf between utterances."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        device: int | None = None,
        max_buffered_chunks: int = 250,  # ~8s @ 32ms/chunk
    ) -> None:
        self._sample_rate = sample_rate
        self._chunk_samples = chunk_samples
        self._device = device
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max(10, max_buffered_chunks))
        self._paused = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self.clear()

    def pause(self) -> None:
        self._paused.set()
        self.clear()

    def resume(self) -> None:
        self._paused.clear()

    def clear(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _reader_loop(self) -> None:
        import sounddevice as sd

        with sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._chunk_samples,
            device=self._device,
        ) as stream:
            while not self._stop.is_set():
                data, _ = stream.read(self._chunk_samples)
                if self._paused.is_set():
                    continue
                mono = data[:, 0].copy()
                try:
                    self._queue.put_nowait(mono)
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(mono)
                    except queue.Full:
                        pass

    def record_until_silence(
        self,
        detector: EndOfSpeechDetector,
        *,
        stop_event: threading.Event | None = None,
        quiet: bool = False,
        fresh: bool = False,
    ) -> object | None:
        """Read from the always-open stream until VAD signals end-of-speech."""
        if fresh:
            self.clear()
        self.resume()

        def _read_chunk() -> object | None:
            try:
                return self._queue.get(timeout=0.05)
            except queue.Empty:
                return None

        return _collect_utterance(
            _read_chunk,
            detector,
            stop_event=stop_event,
            quiet=quiet,
        )


def record_until_silence(
    detector: EndOfSpeechDetector,
    *,
    sample_rate: int = 16000,
    chunk_samples: int = 512,
    device: int | None = None,
    stop_event: threading.Event | None = None,
    quiet: bool = False,
) -> object | None:
    """Capture mono float32 16 kHz audio until VAD signals end-of-speech."""
    import sounddevice as sd

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=chunk_samples,
        device=device,
    ) as stream:
        def _read_chunk() -> object | None:
            data, _ = stream.read(chunk_samples)
            return data[:, 0].copy()

        return _collect_utterance(
            _read_chunk,
            detector,
            stop_event=stop_event,
            quiet=quiet,
        )


def stop_audio_playback() -> None:
    """Immediately stop any active sounddevice playback."""
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        pass


def play_audio_interruptible(
    samples: object,
    sample_rate: int,
    stop_event: threading.Event | None = None,
    *,
    chunk_ms: int = 25,
) -> bool:
    """Play mono float32 PCM via PortAudio's buffered callback (clean audio + instant stop)."""
    import numpy as np
    import sounddevice as sd

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True
    if stop_event is not None and stop_event.is_set():
        return False

    duration_s = arr.size / float(sample_rate)
    poll_s = max(0.015, chunk_ms / 1000.0)
    sd.play(arr, samplerate=sample_rate, blocking=False)

    elapsed = 0.0
    while elapsed < duration_s:
        if stop_event is not None and stop_event.is_set():
            sd.stop()
            return False
        step = min(poll_s, duration_s - elapsed)
        if stop_event is not None:
            if stop_event.wait(step):
                sd.stop()
                return False
        else:
            threading.Event().wait(step)
        elapsed += step

    if stop_event is not None and stop_event.is_set():
        sd.stop()
        return False
    sd.wait()
    return True


def encode_audio_for_gemini(
    audio: object,
    sample_rate: int = 16000,
    bitrate: int = 32000,
) -> tuple[bytes, str]:
    """Encode 16 kHz mono float32 PCM to compact MP3 (via PyAV), falling back to WAV."""
    import numpy as np

    pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
    if pcm.size == 0:
        return b"", "audio/mp3"

    pcm = np.clip(pcm, -1.0, 1.0)
    try:
        import av

        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="mp3")
        stream = container.add_stream("mp3", rate=sample_rate)
        stream.codec_context.layout = "mono"
        stream.codec_context.bit_rate = bitrate
        frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
        container.close()
        mp3_bytes = buf.getvalue()
        if mp3_bytes:
            return mp3_bytes, "audio/mp3"
    except Exception:
        pass

    # Stdlib fallback: 16-bit mono PCM WAV.
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())
    return wav_buf.getvalue(), "audio/wav"
