from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from assistant.config import load_settings
from assistant.engine import AssistantEngine
from assistant.llm import GeminiProvider, OllamaProvider
from assistant.logger import ConversationLogger
from assistant.ollama_manager import OllamaServerManager
from assistant.tools import build_default_registry
from assistant.voice.audio_io import list_input_devices, play_chime, record_until_silence
from assistant.voice.hotkey import GlobalHotkeyListener
from assistant.voice.stt import FasterWhisperSTT, STTProvider
from assistant.voice.text_utils import parse_spoken_confirmation, prepare_for_speech
from assistant.voice.tts import TTSProvider, build_tts_provider
from assistant.voice.vad import EndOfSpeechDetector, load_speech_scorer

RecordFn = Callable[[int], object | None]
ChimeFn = Callable[[str], None]


def _humanize_tool_name(name: str) -> str:
    return name.replace("_", " ")


class VoiceLoop:
    """Push-to-talk orchestrator wrapping AssistantEngine unchanged."""

    def __init__(
        self,
        engine: AssistantEngine,
        stt: STTProvider,
        tts: TTSProvider,
        *,
        record_fn: RecordFn,
        chime_fn: ChimeFn | None = None,
        assistant_name: str = "Jarvis",
        max_record_seconds: int = 15,
    ) -> None:
        self._engine = engine
        self._stt = stt
        self._tts = tts
        self._record_fn = record_fn
        self._chime = chime_fn or (lambda _kind: None)
        self._assistant_name = assistant_name
        self._max_record_seconds = max_record_seconds
        self._stop_speech = threading.Event()
        self._busy_lock = threading.Lock()
        self._state = "IDLE"

    @property
    def state(self) -> str:
        return self._state

    def interrupt(self) -> None:
        """Stop current TTS playback (barge-in)."""
        self._stop_speech.set()

    def _voice_confirm(self, tool_name: str, args: dict[str, Any]) -> bool:
        readable = _humanize_tool_name(tool_name)
        target = args.get("target") or (", ".join(args.get("paths", [])) if args.get("paths") else "")
        prompt = (
            f"Confirm {readable} on {target}? Say yes to proceed or no to cancel."
            if target
            else f"Should I {readable}? Say yes to proceed or no to cancel."
        )
        print(f"  [confirm] {prompt} (args: {json.dumps(args)})")
        self._stop_speech.clear()
        self._tts.speak(prompt, stop_event=self._stop_speech)

        self._chime("listen")
        audio = self._record_fn(6)
        if audio is None:
            self._chime("cancel")
            return False

        transcript = self._stt.transcribe(audio).strip()
        print(f"  [confirm heard] {transcript!r}")
        decision = parse_spoken_confirmation(transcript)
        if decision is True:
            return True
        self._chime("cancel")
        return False

    def _on_tool_event(self, tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        status = "ok" if result.get("ok") else ("cancelled" if result.get("cancelled") else "error")
        formatted_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
        print(f"  [tool] {tool_name}({formatted_args}) -> {status}")

    def run_once(self) -> str | None:
        """Run one listen -> transcribe -> engine -> speak cycle."""
        if not self._busy_lock.acquire(blocking=False):
            # If currently speaking, trigger barge-in interrupt.
            if self._state == "SPEAKING":
                print("  [voice] Interrupted.")
                self.interrupt()
            return None

        try:
            self._stop_speech.clear()
            self._state = "LISTENING"
            print("\n  [listening... speak now]")
            self._chime("listen")
            t_listen = time.monotonic()
            audio = self._record_fn(self._max_record_seconds)
            listen_ms = round((time.monotonic() - t_listen) * 1000)
            if audio is None:
                print(f"  [voice] No speech detected. (listen {listen_ms}ms)")
                return None

            self._chime("done")
            self._state = "THINKING"
            t_stt = time.monotonic()
            transcript = self._stt.transcribe(audio).strip()
            stt_ms = round((time.monotonic() - t_stt) * 1000)
            if not transcript:
                print(f"  [voice] Couldn't catch that. (listen {listen_ms}ms | stt {stt_ms}ms)")
                return None
            print(f"You > {transcript}")

            t_llm = time.monotonic()
            reply = self._engine.handle_turn(
                transcript,
                confirm_fn=self._voice_confirm,
                on_tool_event=self._on_tool_event,
            )
            llm_ms = round((time.monotonic() - t_llm) * 1000)
            print(f"{self._assistant_name} > {reply}")

            meta = self._engine.last_turn_meta
            if meta is not None:
                parts = [meta.route]
                if meta.route == "local_llm":
                    parts.append(meta.model)
                elif meta.route != "local":
                    parts.append(f"{meta.model}/{meta.thinking_level or 'default'}")
                parts.append(f"listen {listen_ms}ms | stt {stt_ms}ms | llm {llm_ms}ms")
                print(f"  [{' | '.join(parts)}]")

            spoken = prepare_for_speech(reply)
            if spoken:
                self._state = "SPEAKING"
                t_tts = time.monotonic()
                self._tts.speak(spoken, stop_event=self._stop_speech)
                tts_ms = round((time.monotonic() - t_tts) * 1000)
                ttfa = getattr(self._tts, "last_ttfa_ms", None)
                backend = getattr(self._tts, "last_backend_name", type(self._tts).__name__)
                ttfa_str = f"ttfa {ttfa}ms | " if ttfa is not None else ""
                print(f"  [tts {backend} | {ttfa_str}finished in {tts_ms}ms]")
            return reply
        finally:
            self._state = "IDLE"
            self._busy_lock.release()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VictorAI Push-to-Talk Voice Mode")
    parser.add_argument("--list-mics", action="store_true", help="List available microphones and exit.")
    parser.add_argument("--mic", type=int, default=None, help="Microphone device index (overrides VOICE_MIC_INDEX).")
    parser.add_argument("--once", action="store_true", help="Listen for one command and exit.")
    parser.add_argument("--no-download-vad", action="store_true", help="Skip downloading Silero VAD ONNX.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.list_mics:
        try:
            mics = list_input_devices()
        except ImportError:
            print("Voice dependencies not installed. Run: uv sync --extra voice", file=sys.stderr)
            return 1
        if not mics:
            print("No input microphones detected.")
            return 1
        print("Available microphones:")
        for mic in mics:
            star = " (default)" if mic["default"] else ""
            print(f"  [{mic['index']}] {mic['name']}{star}")
        return 0

    settings = load_settings()
    has_gemini_key = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your_api_key_here"
    )

    if settings.llm_provider == "gemini" and not has_gemini_key:
        print("Missing GEMINI_API_KEY in .env (or set LLM_PROVIDER=ollama).", file=sys.stderr)
        return 1

    registry = build_default_registry(settings)
    logger = ConversationLogger(log_file=settings.log_file, model=settings.gemini_model)

    cloud_provider = (
        GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.fast_model,
            thinking_level=settings.thinking_level,
            stream_enabled=False,  # Speak complete cleaned response in voice mode.
        )
        if has_gemini_key and settings.llm_provider in {"hybrid", "gemini"}
        else None
    )
    ollama_manager: OllamaServerManager | None = None
    if settings.llm_provider in {"hybrid", "ollama"}:
        ollama_manager = OllamaServerManager(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            llm_library=settings.ollama_llm_library,
            keep_alive=settings.ollama_keep_alive,
            auto_start=settings.ollama_auto_start,
        )
        ollama_manager.ensure_running()

    local_provider = (
        OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            keep_alive=settings.ollama_keep_alive,
            stream_enabled=False,
        )
        if settings.llm_provider in {"hybrid", "ollama"}
        else None
    )

    engine = AssistantEngine(
        registry=registry,
        cloud_provider=cloud_provider,
        local_provider=local_provider,
        provider_mode=settings.llm_provider,
        assistant_name=settings.assistant_name,
        persona=settings.assistant_persona,
        max_tool_rounds=settings.max_tool_rounds,
        logger=logger,
        fast_model=settings.fast_model,
        deep_model=settings.gemini_model,
        local_model=settings.ollama_model,
        fast_thinking=settings.thinking_level,
        deep_thinking=settings.deep_thinking_level,
        fast_path_enabled=settings.fast_path_enabled,
    )

    try:
        scorer, vad_backend = load_speech_scorer(download_if_missing=not args.no_download_vad)
        stt = FasterWhisperSTT(
            model_name=settings.stt_model,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            assistant_name=settings.assistant_name,
        )
        tts = build_tts_provider(
            provider=settings.tts_provider,
            voice=settings.tts_voice,
            rate=settings.tts_rate,
            kokoro_voice=settings.kokoro_voice,
            kokoro_speed=settings.kokoro_speed,
        )
    except ImportError as exc:
        print(
            f"Missing voice dependency ({exc}). Install with: uv sync --extra voice",
            file=sys.stderr,
        )
        return 1

    mic_index = args.mic if args.mic is not None else settings.voice_mic_index

    def _record_fn(max_seconds: int) -> object | None:
        detector = EndOfSpeechDetector(
            scorer,
            silence_ms=settings.vad_silence_ms,
            max_record_ms=max_seconds * 1000,
        )
        return record_until_silence(detector, device=mic_index)

    loop = VoiceLoop(
        engine=engine,
        stt=stt,
        tts=tts,
        record_fn=_record_fn,
        chime_fn=play_chime,
        assistant_name=settings.assistant_name,
        max_record_seconds=settings.voice_max_record_seconds,
    )

    tts_label = (
        f"{settings.tts_provider} ({settings.kokoro_voice}, speed={settings.kokoro_speed})"
        if settings.tts_provider == "kokoro"
        else f"{settings.tts_provider} ({settings.tts_voice})"
    )
    print(
        f"{settings.assistant_name} Voice Mode ready!\n"
        f"  hotkey: {settings.voice_hotkey} (press while speaking to interrupt) | mic: {mic_index if mic_index is not None else 'system default'}\n"
        f"  STT: faster-whisper {settings.stt_model} ({settings.stt_device}/{settings.stt_compute_type})\n"
        f"  VAD: {vad_backend} (silence: {settings.vad_silence_ms}ms) | TTS: {tts_label}\n"
        f"  mode: {settings.llm_provider} | log: {settings.log_file}\n"
        "Press hotkey (or Enter here) to talk. Press Ctrl+C to quit."
    )

    stt.preload()
    preload_tts = getattr(tts, "preload", None)
    if callable(preload_tts):
        preload_tts()

    if args.once:
        loop.run_once()
        return 0

    def _trigger() -> None:
        threading.Thread(target=loop.run_once, daemon=True).start()

    hotkey = GlobalHotkeyListener(settings.voice_hotkey, _trigger)
    try:
        hotkey.start()
    except Exception as exc:
        print(f"  [warn] Global hotkey unavailable ({exc}). Use Enter to talk instead.")

    try:
        while True:
            input()
            _trigger()
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        return 0
    finally:
        hotkey.stop()
        if ollama_manager is not None:
            ollama_manager.stop()


if __name__ == "__main__":
    raise SystemExit(main())
