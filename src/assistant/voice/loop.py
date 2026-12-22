from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time

# Prevent Intel Fortran runtime (pulled in by numpy/onnxruntime) from aborting loudly on Ctrl+C.
os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
from collections.abc import Callable
from typing import Any

from assistant.config import load_settings
from assistant.engine import AssistantEngine
from assistant.llm import GeminiProvider, OllamaProvider
from assistant.logger import ConversationLogger
from assistant.ollama_manager import OllamaServerManager
from assistant.tools import build_default_registry
from assistant.voice.audio_io import (
    ContinuousMicStream,
    encode_audio_for_gemini,
    list_input_devices,
    play_chime,
    record_until_silence,
    resolve_input_device,
    stop_audio_playback,
)
from assistant.voice.hotkey import GlobalHotkeyListener
from assistant.voice.stt import FasterWhisperSTT, STTProvider
from assistant.voice.text_utils import parse_spoken_confirmation, prepare_for_speech
from assistant.voice.tts import TTSProvider, build_tts_provider
from assistant.voice.vad import EndOfSpeechDetector, load_speech_scorer
from assistant.voice.wake import (
    OpenWakeWordDetector,
    is_exit_followup_phrase,
    match_wake_phrase,
)

RecordFn = Callable[[int], object | None]
ChimeFn = Callable[[str], None]


def _humanize_tool_name(name: str) -> str:
    return name.replace("_", " ")


class VoiceLoop:
    """Hands-free wake-word & push-to-talk orchestrator wrapping AssistantEngine unchanged."""

    def __init__(
        self,
        engine: AssistantEngine,
        stt: STTProvider,
        tts: TTSProvider,
        *,
        record_fn: RecordFn,
        quiet_record_fn: RecordFn | None = None,
        chime_fn: ChimeFn | None = None,
        on_mic_pause: Callable[[], None] | None = None,
        on_state_change: Callable[[str, str], None] | None = None,
        assistant_name: str = "Victor",
        max_record_seconds: int = 12,
        wake_phrases: tuple[str, ...] = ("hey victor", "ok victor", "hi victor"),
        followup_seconds: int = 8,
        cooldown_ms: int = 400,
        direct_audio: bool = False,
    ) -> None:
        self._engine = engine
        self._stt = stt
        self._tts = tts
        self._record_fn = record_fn
        self._quiet_record_fn = quiet_record_fn or record_fn
        self._chime = chime_fn or (lambda _kind: None)
        self._on_mic_pause = on_mic_pause or (lambda: None)
        self._on_state_change = on_state_change or (lambda _s, _c: None)
        self._assistant_name = assistant_name
        self._max_record_seconds = max_record_seconds
        self._wake_phrases = wake_phrases
        self._followup_seconds = max(0, followup_seconds)
        self._cooldown_s = max(0.0, cooldown_ms / 1000.0)
        self._direct_audio = direct_audio
        self._stop_speech = threading.Event()
        self._cancel_listen = threading.Event()
        self._busy_lock = threading.Lock()
        self._state = "IDLE"
        self._cooldown_until = 0.0
        self._followup_until = 0.0

    @property
    def state(self) -> str:
        return self._state

    def _set_state(self, state: str, caption: str = "") -> None:
        self._state = state
        try:
            self._on_state_change(state, caption)
        except Exception:
            pass

    @property
    def in_followup(self) -> bool:
        return self._followup_seconds > 0 and time.monotonic() < self._followup_until

    def interrupt(self) -> None:
        """Stop current TTS playback immediately (barge-in)."""
        self._stop_speech.set()
        stop_audio_playback()
        self._cooldown_until = time.monotonic() + self._cooldown_s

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
        self._on_mic_pause()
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

    def _speak_reply(self, reply: str) -> None:
        spoken = prepare_for_speech(reply)
        if not spoken:
            return
        self._set_state("SPEAKING", spoken)
        self._on_mic_pause()
        t_tts = time.monotonic()
        self._tts.speak(spoken, stop_event=self._stop_speech)
        tts_ms = round((time.monotonic() - t_tts) * 1000)
        # Keep mic paused through cooldown so speaker echo never re-enters the wake buffer;
        # the next record_until_silence() call resumes automatically once cooldown ends.
        ttfa = getattr(self._tts, "last_ttfa_ms", None)
        backend = getattr(self._tts, "last_backend_name", type(self._tts).__name__)
        ttfa_str = f"ttfa {ttfa}ms | " if ttfa is not None else ""
        print(f"  [tts {backend} | {ttfa_str}finished in {tts_ms}ms]")
        self._cooldown_until = time.monotonic() + self._cooldown_s

    def _execute_transcript(
        self,
        transcript: str,
        *,
        listen_ms: int = 0,
        stt_ms: int = 0,
    ) -> str:
        self._set_state("THINKING", transcript)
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

        self._speak_reply(reply)

        if self._stop_speech.is_set():
            # Keep a short follow-up open after barge-in so user can immediately speak next request.
            self._followup_until = time.monotonic() + max(self._followup_seconds, 6)
            print("  [interrupted — listening for next command]")
        elif self._followup_seconds > 0 and not is_exit_followup_phrase(transcript):
            self._followup_until = time.monotonic() + self._followup_seconds
            print(f"  [follow-up open for {self._followup_seconds}s]")
        else:
            self._followup_until = 0.0
        return reply

    def _can_direct_audio(self) -> bool:
        return self._direct_audio and bool(
            getattr(self._engine, "supports_direct_audio", lambda: False)()
        )

    def _execute_audio(self, audio: object, *, listen_ms: int = 0) -> str | None:
        """Send captured command audio straight to Gemini (skipping local STT), with fallback."""
        self._set_state("THINKING", "Processing voice command...")
        t_enc = time.monotonic()
        audio_bytes, mime_type = encode_audio_for_gemini(audio)
        enc_ms = round((time.monotonic() - t_enc) * 1000)
        if not audio_bytes:
            return None

        size_kb = len(audio_bytes) / 1024.0
        print(f"You > [voice audio, {size_kb:.1f} KB]")
        t_llm = time.monotonic()
        try:
            reply = self._engine.handle_audio_turn(
                audio_bytes,
                mime_type=mime_type,
                confirm_fn=self._voice_confirm,
                on_tool_event=self._on_tool_event,
            )
        except Exception as exc:
            print(f"  [voice] Direct audio failed ({type(exc).__name__}: {exc}); falling back to local STT.")
            t_stt = time.monotonic()
            transcript = self._stt.transcribe(audio).strip()
            stt_ms = round((time.monotonic() - t_stt) * 1000)
            if not transcript:
                return None
            return self._execute_transcript(transcript, listen_ms=listen_ms, stt_ms=stt_ms)

        llm_ms = round((time.monotonic() - t_llm) * 1000)
        if reply.strip() == "[NO_SPEECH]":
            print(f"  [voice] Ignored background noise. (listen {listen_ms}ms | llm {llm_ms}ms)")
            return None

        print(f"{self._assistant_name} > {reply}")
        meta = self._engine.last_turn_meta
        if meta is not None:
            print(
                f"  [direct_audio | {meta.model}/{meta.thinking_level or 'default'} | "
                f"listen {listen_ms}ms | enc {enc_ms}ms | llm {llm_ms}ms]"
            )

        self._speak_reply(reply)
        if self._stop_speech.is_set():
            self._followup_until = time.monotonic() + max(self._followup_seconds, 6)
            print("  [interrupted — listening for next command]")
        elif self._followup_seconds > 0:
            self._followup_until = time.monotonic() + self._followup_seconds
            print(f"  [follow-up open for {self._followup_seconds}s]")
        else:
            self._followup_until = 0.0
        return reply

    def run_once(self) -> str | None:
        """Run one push-to-talk listen -> transcribe -> engine -> speak cycle."""
        if not self._busy_lock.acquire(blocking=False):
            if self._state == "SPEAKING":
                print("  [voice] Interrupted.")
                self.interrupt()
            return None

        try:
            self._stop_speech.clear()
            self._cancel_listen.clear()
            self._set_state("LISTENING", "Speak now...")
            print("\n  [listening... speak now]")
            self._chime("listen")
            t_listen = time.monotonic()
            audio = self._record_fn(self._max_record_seconds)
            listen_ms = round((time.monotonic() - t_listen) * 1000)
            if audio is None:
                print(f"  [voice] No speech detected. (listen {listen_ms}ms)")
                return None

            self._chime("done")
            if self._can_direct_audio():
                return self._execute_audio(audio, listen_ms=listen_ms)

            t_stt = time.monotonic()
            transcript = self._stt.transcribe(audio).strip()
            stt_ms = round((time.monotonic() - t_stt) * 1000)
            if not transcript:
                print(f"  [voice] Couldn't catch that. (listen {listen_ms}ms | stt {stt_ms}ms)")
                return None

            return self._execute_transcript(transcript, listen_ms=listen_ms, stt_ms=stt_ms)
        finally:
            self._set_state("IDLE")
            self._busy_lock.release()

    def process_wake_utterance(
        self,
        audio: object,
        *,
        listen_ms: int = 0,
    ) -> tuple[bool, str | None]:
        """Handle one background VAD-captured utterance for wake-phrase activation."""
        if not self._busy_lock.acquire(blocking=False):
            return False, None

        try:
            self._stop_speech.clear()
            t_stt = time.monotonic()
            transcript = self._stt.transcribe(audio).strip()
            stt_ms = round((time.monotonic() - t_stt) * 1000)
            if not transcript:
                return False, None

            match = match_wake_phrase(transcript, self._wake_phrases)
            if not match.matched:
                print(f"  [wake miss | stt {stt_ms}ms] heard: {transcript!r}")
                return False, None

            # One-breath command: "Hey Victor, open Chrome"
            if match.command:
                self._chime("done")
                reply = self._execute_transcript(match.command, listen_ms=listen_ms, stt_ms=stt_ms)
                return True, reply

            # Wake-only utterance: "Hey Victor" -> chime and record command
            self._set_state("LISTENING", f"Heard '{match.phrase}' — speak now...")
            print(f"\n  [wake: '{match.phrase}' — listening...]")
            self._chime("listen")
            t_cmd = time.monotonic()
            cmd_audio = self._record_fn(self._max_record_seconds)
            cmd_listen_ms = round((time.monotonic() - t_cmd) * 1000)
            if cmd_audio is None:
                print("  [voice] No command heard.")
                return True, None

            self._chime("done")
            if self._can_direct_audio():
                reply = self._execute_audio(cmd_audio, listen_ms=cmd_listen_ms)
                return True, reply

            t_cmd_stt = time.monotonic()
            command = self._stt.transcribe(cmd_audio).strip()
            cmd_stt_ms = round((time.monotonic() - t_cmd_stt) * 1000)
            if not command:
                print("  [voice] Couldn't catch that command.")
                return True, None

            reply = self._execute_transcript(command, listen_ms=cmd_listen_ms, stt_ms=cmd_stt_ms)
            return True, reply
        finally:
            self._set_state("IDLE")
            self._busy_lock.release()

    def process_followup_utterance(
        self,
        audio: object,
        *,
        listen_ms: int = 0,
    ) -> str | None:
        """Handle speech received inside the follow-up window without repeating wake phrase."""
        if not self._busy_lock.acquire(blocking=False):
            return None

        try:
            self._stop_speech.clear()
            if self._can_direct_audio():
                self._chime("done")
                return self._execute_audio(audio, listen_ms=listen_ms)

            t_stt = time.monotonic()
            transcript = self._stt.transcribe(audio).strip()
            stt_ms = round((time.monotonic() - t_stt) * 1000)
            if not transcript:
                return None

            # Strip wake phrase politely if user said it anyway during follow-up.
            match = match_wake_phrase(transcript, self._wake_phrases)
            if match.matched and match.command:
                transcript = match.command

            self._chime("done")
            return self._execute_transcript(transcript, listen_ms=listen_ms, stt_ms=stt_ms)
        finally:
            self._set_state("IDLE")
            self._busy_lock.release()

    def trigger_manual(self) -> None:
        """Called by Ctrl+Space / Enter in either wake or PTT mode."""
        state = self._state
        if state in {"SPEAKING", "THINKING"}:
            print(f"  [voice] Interrupted ({state.lower()}).")
            self.interrupt()
            return
        if state == "LISTENING":
            return
        self._cancel_listen.set()
        threading.Thread(target=self.run_once, daemon=True).start()

    def run_wake_phrase_forever(self, stop_event: threading.Event) -> None:
        """Continuously listen locally via Silero VAD + Whisper for wake phrases."""
        phrases_label = ", ".join(f"'{p}'" for p in self._wake_phrases)
        print(f"  [wake] Say {phrases_label} (or press Ctrl+Space anytime).")

        while not stop_event.is_set():
            if self._state != "IDLE" or time.monotonic() < self._cooldown_until:
                stop_event.wait(0.05)
                continue

            self._cancel_listen.clear()
            t0 = time.monotonic()
            # Keep quiet_record_fn responsive to manual hotkey cancellation.
            audio = self._quiet_record_fn(8)
            listen_ms = round((time.monotonic() - t0) * 1000)
            if stop_event.is_set() or audio is None or self._cancel_listen.is_set():
                continue

            if self.in_followup:
                self.process_followup_utterance(audio, listen_ms=listen_ms)
            else:
                self.process_wake_utterance(audio, listen_ms=listen_ms)

    def run_openwakeword_forever(
        self,
        detector: OpenWakeWordDetector,
        stop_event: threading.Event,
        *,
        mic_index: int | None = None,
    ) -> None:
        """Continuously listen via dedicated ultra-low-CPU openWakeWord ONNX model."""
        import numpy as np
        import sounddevice as sd

        detector.load()
        chunk = OpenWakeWordDetector.CHUNK_SAMPLES
        print("  [wake] openWakeWord ONNX listener active (or press Ctrl+Space anytime).")

        while not stop_event.is_set():
            if self._state != "IDLE" or time.monotonic() < self._cooldown_until:
                stop_event.wait(0.05)
                continue

            triggered = False
            with sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=chunk,
                device=mic_index,
            ) as stream:
                while not stop_event.is_set() and self._state == "IDLE":
                    if time.monotonic() < self._cooldown_until:
                        time.sleep(0.05)
                        continue
                    data, _ = stream.read(chunk)
                    pcm_int16 = (np.clip(data[:, 0], -1.0, 1.0) * 32767).astype(np.int16)
                    hit, _score = detector.feed(pcm_int16)
                    if hit:
                        triggered = True
                        break

            if triggered and not stop_event.is_set():
                self.run_once()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VictorAI Voice Mode (Hands-Free Wake + PTT)")
    parser.add_argument("--list-mics", action="store_true", help="List available microphones and exit.")
    parser.add_argument("--mic", type=int, default=None, help="Microphone device index (overrides VOICE_MIC_INDEX).")
    parser.add_argument("--once", action="store_true", help="Listen for one command and exit.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--ptt", action="store_true", help="Push-to-talk only (disable wake activation).")
    mode_group.add_argument("--wake", action="store_true", help="Force hands-free wake activation.")
    parser.add_argument(
        "--wake-backend",
        choices=["wake_phrase", "openwakeword"],
        default=None,
        help="Override WAKE_BACKEND from .env.",
    )
    parser.add_argument("--no-download-vad", action="store_true", help="Skip downloading Silero VAD ONNX.")
    parser.add_argument("--no-hud", action="store_true", help="Disable the floating status pill HUD.")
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

    logger = ConversationLogger(log_file=settings.log_file, model=settings.gemini_model)

    cloud_provider = (
        GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.fast_model,
            thinking_level=settings.thinking_level,
            stream_enabled=False,
        )
        if has_gemini_key and settings.llm_provider in {"hybrid", "gemini"}
        else None
    )
    registry = build_default_registry(
        settings,
        vision_fn=(cloud_provider.describe_image if cloud_provider is not None else None),
    )
    mcp_manager = None
    if settings.mcp_enabled:
        from assistant.mcp_client import MCPManager

        mcp_manager = MCPManager(settings.mcp_config_path)
        mcp_manager.connect_all(registry)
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
            wake_phrases=settings.wake_phrases,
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

    mic_index, mic_label = resolve_input_device(
        args.mic if args.mic is not None else settings.voice_mic_index,
        settings.voice_mic_name,
    )

    activation_mode = (
        "ptt"
        if args.ptt
        else ("wake" if args.wake else settings.voice_activation_mode)
    )
    wake_backend = args.wake_backend or settings.wake_backend
    wake_silence_ms = max(settings.vad_silence_ms, 850)

    use_continuous_mic = activation_mode == "wake" and wake_backend == "wake_phrase" and not args.once
    mic_stream: ContinuousMicStream | None = (
        ContinuousMicStream(device=mic_index) if use_continuous_mic else None
    )

    def _record_fn(max_seconds: int) -> object | None:
        detector = EndOfSpeechDetector(
            scorer,
            silence_ms=wake_silence_ms if use_continuous_mic else settings.vad_silence_ms,
            max_record_ms=max_seconds * 1000,
        )
        if mic_stream is not None:
            return mic_stream.record_until_silence(detector, fresh=True)
        return record_until_silence(detector, device=mic_index)

    cancel_quiet = threading.Event()

    def _quiet_record_fn(max_seconds: int) -> object | None:
        detector = EndOfSpeechDetector(
            scorer,
            min_speech_ms=400,  # Ignore brief clicks/coughs that cause Whisper hallucinations.
            silence_ms=wake_silence_ms,
            initial_timeout_ms=max_seconds * 1000,
            # Allow a full command even if speech begins near the end of the idle window.
            max_record_ms=(max_seconds + settings.voice_max_record_seconds) * 1000,
        )
        if mic_stream is not None:
            return mic_stream.record_until_silence(
                detector,
                stop_event=cancel_quiet,
                quiet=True,
                fresh=False,
            )
        return record_until_silence(
            detector,
            device=mic_index,
            stop_event=cancel_quiet,
            quiet=True,
        )

    from assistant.voice.hud import StatusHUD

    hud: StatusHUD | None = None
    hud_callback: Callable[[str, str], None] | None = None
    if not args.no_hud and not args.once:
        hud = StatusHUD(assistant_name=settings.assistant_name)
        if hud.start():
            hud_callback = hud.update
        else:
            hud = None

    loop = VoiceLoop(
        engine=engine,
        stt=stt,
        tts=tts,
        record_fn=_record_fn,
        quiet_record_fn=_quiet_record_fn,
        chime_fn=play_chime,
        on_mic_pause=(mic_stream.pause if mic_stream is not None else None),
        on_state_change=hud_callback,
        assistant_name=settings.assistant_name,
        max_record_seconds=settings.voice_max_record_seconds,
        wake_phrases=settings.wake_phrases,
        followup_seconds=settings.wake_followup_seconds,
        cooldown_ms=settings.wake_cooldown_ms,
        direct_audio=settings.voice_direct_audio and engine.supports_direct_audio(),
    )
    if hud is not None:
        hud._on_click = loop.trigger_manual

    # Wire quiet-listener cancellation so Ctrl+Space interrupts wake waiting cleanly.
    loop._cancel_listen = cancel_quiet  # type: ignore[assignment]

    tts_label = (
        f"{settings.tts_provider} ({settings.kokoro_voice}, speed={settings.kokoro_speed})"
        if settings.tts_provider == "kokoro"
        else f"{settings.tts_provider} ({settings.tts_voice})"
    )
    direct_label = (
        f"on ({settings.fast_model})"
        if settings.voice_direct_audio and engine.supports_direct_audio()
        else "off"
    )
    print(
        f"{settings.assistant_name} Voice Mode ready!\n"
        f"  activation: {activation_mode}"
        + (f" ({wake_backend})" if activation_mode == "wake" else "")
        + f" | hotkey override: {settings.voice_hotkey}\n"
        f"  mic: {mic_label}\n"
        f"  STT: faster-whisper {settings.stt_model} ({settings.stt_device}/{settings.stt_compute_type}) | direct audio: {direct_label}\n"
        f"  VAD: {vad_backend} (silence: {settings.vad_silence_ms}ms) | TTS: {tts_label}\n"
        f"  mode: {settings.llm_provider} | follow-up: {settings.wake_followup_seconds}s | log: {settings.log_file}\n"
        "Press Ctrl+C to quit."
    )

    stt.preload()
    preload_tts = getattr(tts, "preload", None)
    if callable(preload_tts):
        preload_tts()

    if args.once:
        loop.run_once()
        return 0

    def _on_hotkey() -> None:
        print(f"  [hotkey] {settings.voice_hotkey} (state={loop.state})")
        loop.trigger_manual()

    stop_event = threading.Event()
    hotkey = GlobalHotkeyListener(settings.voice_hotkey, _on_hotkey)
    try:
        hotkey.start()
    except Exception as exc:
        print(f"  [warn] Global hotkey unavailable ({exc}). Use Enter to talk/interrupt.")

    def _console_enter_loop() -> None:
        while not stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            loop.trigger_manual()

    try:
        if activation_mode == "wake":
            # Also let Enter interrupt or force-listen in case VS Code / IME captures Ctrl+Space.
            threading.Thread(target=_console_enter_loop, daemon=True).start()
            if wake_backend == "openwakeword":
                model_spec = settings.wake_model_path or "hey_jarvis"
                try:
                    detector = OpenWakeWordDetector(model_spec, threshold=settings.wake_threshold)
                    loop.run_openwakeword_forever(detector, stop_event, mic_index=mic_index)
                except ImportError:
                    print(
                        "  [warn] openwakeword not installed (run `uv sync --extra wake`). "
                        "Falling back to wake_phrase mode."
                    )
                    if mic_stream is None:
                        mic_stream = ContinuousMicStream(device=mic_index)
                    mic_stream.start()
                    loop.run_wake_phrase_forever(stop_event)
            else:
                if mic_stream is not None:
                    mic_stream.start()
                loop.run_wake_phrase_forever(stop_event)
        else:
            print("Press hotkey (or Enter here) to talk/interrupt. Press Ctrl+C to quit.")
            while True:
                input()
                loop.trigger_manual()
    except (EOFError, KeyboardInterrupt):
        stop_event.set()
        cancel_quiet.set()
        print("\nGoodbye!")
        return 0
    finally:
        # Suppress duplicate Ctrl+C while background threads/Ollama finish shutting down.
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        except Exception:
            pass
        stop_event.set()
        cancel_quiet.set()
        if hud is not None:
            hud.stop()
        if mic_stream is not None:
            mic_stream.stop()
        hotkey.stop()
        if mcp_manager is not None:
            mcp_manager.close()
        if ollama_manager is not None:
            ollama_manager.stop()


if __name__ == "__main__":
    raise SystemExit(main())
