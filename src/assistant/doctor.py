from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from assistant.config import Settings, load_settings
from assistant.ollama_manager import is_server_up
from assistant.tools.app_index import AppIndex


@dataclass(frozen=True)
class CheckResult:
    status: str  # "OK" | "WARN" | "FAIL"
    name: str
    detail: str


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _cached_whisper_models() -> list[str]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.is_dir():
        return []
    found: list[str] = []
    for entry in hub.glob("models--Systran--faster-whisper-*"):
        snapshots = entry / "snapshots"
        if any(snapshots.rglob("model.bin")) if snapshots.is_dir() else False:
            found.append(entry.name.replace("models--Systran--faster-whisper-", ""))
    return sorted(found)


def run_doctor(settings: Settings | None = None) -> list[CheckResult]:
    """Run health checks across LLM, voice, models, apps, vision, and HUD."""
    cfg = settings or load_settings()
    checks: list[CheckResult] = []

    # 1. Python
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(CheckResult("OK", "Python", f"{py_ver} ({sys.platform})"))

    # 2. Gemini API key (masked!)
    has_key = bool(cfg.gemini_api_key and cfg.gemini_api_key != "your_api_key_here")
    if has_key:
        checks.append(
            CheckResult(
                "OK",
                "Gemini API",
                f"key set | fast={cfg.fast_model} | deep={cfg.gemini_model}",
            )
        )
    elif cfg.llm_provider == "gemini":
        checks.append(CheckResult("FAIL", "Gemini API", "GEMINI_API_KEY missing (required for LLM_PROVIDER=gemini)"))
    else:
        checks.append(CheckResult("WARN", "Gemini API", "GEMINI_API_KEY unset (direct audio & screen vision disabled)"))

    # 3. Ollama local LLM
    if cfg.llm_provider in {"hybrid", "ollama"}:
        if is_server_up(cfg.ollama_base_url, timeout=0.8):
            checks.append(
                CheckResult("OK", "Ollama", f"running at {cfg.ollama_base_url} (model={cfg.ollama_model})")
            )
        else:
            checks.append(
                CheckResult(
                    "WARN",
                    "Ollama",
                    f"not running right now (auto_start={'on' if cfg.ollama_auto_start else 'off'}, lib={cfg.ollama_llm_library})",
                )
            )
    else:
        checks.append(CheckResult("OK", "Ollama", "skipped (LLM_PROVIDER=gemini)"))

    # 4. Core voice libraries
    voice_pkgs = ("sounddevice", "faster_whisper", "onnxruntime", "kokoro_onnx", "av", "pynput")
    missing_voice = [p for p in voice_pkgs if not _has_module(p)]
    if not missing_voice:
        checks.append(CheckResult("OK", "Voice deps", "all installed (0 MB VRAM CPU stack)"))
    else:
        checks.append(
            CheckResult(
                "WARN",
                "Voice deps",
                f"missing: {', '.join(missing_voice)} (run: uv sync --extra voice)",
            )
        )

    # 5. Optional acoustic wake word
    if _has_module("openwakeword"):
        checks.append(CheckResult("OK", "Wake word", "openwakeword installed"))
    else:
        checks.append(
            CheckResult(
                "WARN",
                "Wake word",
                f"using '{cfg.wake_backend}' (optional: uv sync --extra wake for openWakeWord)",
            )
        )

    # 6. Local ONNX model files
    silero = Path("data/models/silero_vad.onnx")
    kokoro_model = Path("data/models/kokoro-v1.0.int8.onnx")
    kokoro_voices = Path("data/models/voices-v1.0.bin")
    missing_models = [p.name for p in (silero, kokoro_model, kokoro_voices) if not p.is_file()]
    if not missing_models:
        checks.append(CheckResult("OK", "Local models", "Silero VAD + Kokoro ONNX ready"))
    else:
        checks.append(CheckResult("WARN", "Local models", f"missing: {', '.join(missing_models)}"))

    # 7. Cached Whisper STT models
    cached_stt = _cached_whisper_models()
    if cfg.stt_model in cached_stt:
        checks.append(
            CheckResult(
                "OK",
                "Whisper cache",
                f"'{cfg.stt_model}' cached | direct_audio={'on' if cfg.voice_direct_audio else 'off'}",
            )
        )
    else:
        hint = f" (cached: {', '.join(cached_stt)})" if cached_stt else ""
        checks.append(CheckResult("WARN", "Whisper cache", f"'{cfg.stt_model}' not downloaded yet{hint}"))

    # 8. Microphones
    if _has_module("sounddevice"):
        try:
            from assistant.voice.audio_io import list_input_devices, resolve_input_device

            mics = list_input_devices()
            _, active_label = resolve_input_device(cfg.voice_mic_index, cfg.voice_mic_name)
            if mics:
                checks.append(CheckResult("OK", "Microphones", f"{len(mics)} found | active: {active_label}"))
            else:
                checks.append(CheckResult("FAIL", "Microphones", "no input microphone detected"))
        except Exception as exc:
            checks.append(CheckResult("WARN", "Microphones", f"probe error ({type(exc).__name__})"))

    # 9. Installed Windows apps index
    if sys.platform == "win32":
        try:
            apps = AppIndex().load()
            checks.append(CheckResult("OK", "App discovery", f"{len(apps)} installed apps & shortcuts indexed"))
        except Exception as exc:
            checks.append(CheckResult("WARN", "App discovery", f"index error ({type(exc).__name__})"))

    # 10. Screen Vision & HUD
    cap_backend = "mss" if _has_module("mss") else ("win32-gdi" if sys.platform == "win32" else "none")
    if cap_backend != "none" and _has_module("av") and has_key:
        checks.append(CheckResult("OK", "Screen Vision", f"ready ({cap_backend} + PyAV JPEG + Gemini)"))
    elif cap_backend == "none":
        checks.append(CheckResult("WARN", "Screen Vision", "install `mss` for screen capture"))
    elif not has_key:
        checks.append(CheckResult("WARN", "Screen Vision", f"capture ready ({cap_backend}), needs GEMINI_API_KEY"))
    else:
        checks.append(CheckResult("WARN", "Screen Vision", "PyAV missing for JPEG encoding"))

    checks.append(
        CheckResult(
            "OK" if _has_module("tkinter") else "WARN",
            "Floating HUD",
            "tkinter ready" if _has_module("tkinter") else "tkinter unavailable",
        )
    )

    # 11. MCP servers
    if cfg.mcp_enabled:
        from assistant.mcp_client import load_mcp_config

        servers = load_mcp_config(cfg.mcp_config_path)
        if servers:
            names = ", ".join(s.name for s in servers)
            checks.append(CheckResult("OK", "MCP servers", f"enabled ({names}) via {cfg.mcp_config_path}"))
        else:
            checks.append(
                CheckResult("WARN", "MCP servers", f"MCP_ENABLED=true but no enabled servers in {cfg.mcp_config_path}")
            )
    else:
        checks.append(CheckResult("OK", "MCP servers", "disabled (set MCP_ENABLED=true with mcp.json)"))
    return checks


def print_doctor_report(checks: list[CheckResult]) -> int:
    print("VictorAI Doctor Report")
    print("-" * 64)
    has_fail = False
    for item in checks:
        if item.status == "FAIL":
            has_fail = True
        print(f"  [{item.status:4s}] {item.name:<14s} {item.detail}")
    print("-" * 64)
    ok_count = sum(1 for c in checks if c.status == "OK")
    warn_count = sum(1 for c in checks if c.status == "WARN")
    fail_count = sum(1 for c in checks if c.status == "FAIL")
    print(f"Summary: {ok_count} ok, {warn_count} warn, {fail_count} fail")
    return 1 if has_fail else 0
