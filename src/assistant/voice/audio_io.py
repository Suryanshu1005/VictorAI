from __future__ import annotations

import threading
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


def record_until_silence(
    detector: EndOfSpeechDetector,
    *,
    sample_rate: int = 16000,
    chunk_samples: int = 512,
    device: int | None = None,
    stop_event: threading.Event | None = None,
) -> object | None:
    """Capture mono float32 16 kHz audio until VAD signals end-of-speech."""
    import numpy as np
    import sounddevice as sd

    detector.reset()
    frames: list[np.ndarray] = []
    peak = 0.0

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=chunk_samples,
        device=device,
    ) as stream:
        while True:
            if stop_event is not None and stop_event.is_set():
                return None
            data, _ = stream.read(chunk_samples)
            mono = data[:, 0].copy()
            chunk_peak = float(np.max(np.abs(mono))) if mono.size else 0.0
            if chunk_peak > peak:
                peak = chunk_peak
            frames.append(mono)
            if detector.feed(mono):
                break

    if not detector.speech_started or not frames:
        print(
            f"  [voice] Mic stats: peak={peak:.4f}, max_vad={detector.max_score:.2f} "
            "(if peak < 0.01, check mute or pass --mic <index>)"
        )
        return None
    return np.concatenate(frames, axis=0)


def play_audio_interruptible(
    samples: object,
    sample_rate: int,
    stop_event: threading.Event | None = None,
    *,
    chunk_ms: int = 40,
) -> bool:
    """Play mono float32 PCM samples, stopping promptly if stop_event is set."""
    import numpy as np
    import sounddevice as sd

    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return True

    chunk_size = max(256, int(sample_rate * chunk_ms / 1000))
    pos = 0
    interrupted = False

    with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
        while pos < arr.size:
            if stop_event is not None and stop_event.is_set():
                interrupted = True
                break
            end = min(arr.size, pos + chunk_size)
            stream.write(arr[pos:end].reshape(-1, 1))
            pos = end

    return not interrupted
