from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

VALID_THINKING_LEVELS = {"minimal", "low", "medium", "high"}
VALID_PROVIDERS = {"hybrid", "ollama", "gemini"}
VALID_TTS_PROVIDERS = {"kokoro", "edge", "sapi5"}
VALID_PERSONAS = {"jarvis", "friendly", "witty", "minimal"}
VALID_ACTIVATION_MODES = {"wake", "ptt"}
VALID_WAKE_BACKENDS = {"wake_phrase", "openwakeword"}


def _clean_thinking_level(raw: str, default: str) -> str:
    value = raw.strip().lower()
    if value in {"off", "none", "default"}:
        return ""
    if value in VALID_THINKING_LEVELS:
        return value
    return default


def _clean_provider(raw: str, default: str = "hybrid") -> str:
    value = raw.strip().lower()
    if value in VALID_PROVIDERS:
        return value
    return default


def _clean_tts_provider(raw: str, default: str = "kokoro") -> str:
    value = raw.strip().lower()
    if value in VALID_TTS_PROVIDERS:
        return value
    return default


def _clean_persona(raw: str, default: str = "jarvis") -> str:
    value = raw.strip().lower()
    if value in VALID_PERSONAS:
        return value
    return default


def _clean_choice(raw: str, allowed: set[str], default: str) -> str:
    value = raw.strip().lower()
    return value if value in allowed else default


def _parse_bool(raw: str, default: bool) -> bool:
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_int(raw: str, default: int, *, minimum: int = 1) -> int:
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    gemini_api_key: str
    llm_provider: str = "hybrid"  # "hybrid" | "ollama" | "gemini"
    gemini_model: str = "gemini-3.6-flash"
    fast_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_keep_alive: str = "10m"
    ollama_auto_start: bool = True
    ollama_llm_library: str = "vulkan"
    thinking_level: str = "minimal"
    deep_thinking_level: str = "low"
    fast_path_enabled: bool = True
    stream_enabled: bool = True
    assistant_name: str = "Jarvis"
    assistant_persona: str = "jarvis"
    notes_file: Path = Path("data/notes.md")
    log_file: Path = Path("data/conversations.jsonl")
    max_tool_rounds: int = 10
    # Phase 2 voice settings
    voice_hotkey: str = "<ctrl>+<space>"
    stt_model: str = "base.en"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    tts_provider: str = "kokoro"
    tts_voice: str = "am_michael"
    tts_rate: str = "+6%"
    kokoro_voice: str = "am_michael"
    kokoro_speed: float = 1.05
    vad_silence_ms: int = 550
    voice_max_record_seconds: int = 12
    voice_mic_index: int | None = None
    voice_mic_name: str = ""
    voice_direct_audio: bool = False
    # Phase 3A hands-free wake activation settings
    voice_activation_mode: str = "wake"  # "wake" | "ptt"
    wake_backend: str = "wake_phrase"  # "wake_phrase" | "openwakeword"
    wake_phrases: tuple[str, ...] = ("hey victor", "ok victor", "hi victor")
    wake_threshold: float = 0.5
    wake_model_path: str = ""
    wake_followup_seconds: int = 8
    wake_cooldown_ms: int = 400
    # MCP tool servers (configured via mcp.json)
    mcp_enabled: bool = False
    mcp_config_path: Path = Path("mcp.json")


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from `.env` (if present), overriding stale shell variables."""
    load_dotenv(dotenv_path=env_path, override=True)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    llm_provider = _clean_provider(os.getenv("LLM_PROVIDER", "hybrid"), "hybrid")
    model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
    fast_model = (
        os.getenv("FAST_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    ollama_base_url = (
        os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        or "http://localhost:11434"
    )
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip() or "qwen2.5:3b"
    ollama_keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "10m").strip() or "10m"
    ollama_auto_start = _parse_bool(os.getenv("OLLAMA_AUTO_START", "true"), True)
    ollama_llm_library = os.getenv("OLLAMA_LLM_LIBRARY", "vulkan").strip()
    thinking_level = _clean_thinking_level(os.getenv("THINKING_LEVEL", "minimal"), "minimal")
    deep_thinking_level = _clean_thinking_level(os.getenv("DEEP_THINKING_LEVEL", "low"), "low")
    fast_path_enabled = _parse_bool(os.getenv("FAST_PATH_ENABLED", "true"), True)
    stream_enabled = _parse_bool(os.getenv("STREAM_ENABLED", "true"), True)
    name = os.getenv("ASSISTANT_NAME", "Jarvis").strip() or "Jarvis"
    persona = _clean_persona(os.getenv("ASSISTANT_PERSONA", "jarvis"), "jarvis")
    notes_file = Path(os.getenv("NOTES_FILE", "data/notes.md").strip() or "data/notes.md")
    log_file = Path(
        os.getenv("LOG_FILE", "data/conversations.jsonl").strip() or "data/conversations.jsonl"
    )
    max_rounds = _parse_int(os.getenv("MAX_TOOL_ROUNDS", "10"), 10, minimum=1)

    voice_hotkey = os.getenv("VOICE_HOTKEY", "<ctrl>+<space>").strip() or "<ctrl>+<space>"
    stt_model = os.getenv("STT_MODEL", "base.en").strip() or "base.en"
    stt_device = os.getenv("STT_DEVICE", "cpu").strip() or "cpu"
    stt_compute_type = os.getenv("STT_COMPUTE_TYPE", "int8").strip() or "int8"
    tts_provider = _clean_tts_provider(os.getenv("TTS_PROVIDER", "kokoro"), "kokoro")
    tts_voice = os.getenv("TTS_VOICE", "en-US-AndrewMultilingualNeural").strip() or "en-US-AndrewMultilingualNeural"
    tts_rate = os.getenv("TTS_RATE", "+6%").strip() or "+6%"
    kokoro_voice = os.getenv("KOKORO_VOICE", "am_michael").strip() or "am_michael"
    try:
        kokoro_speed = max(0.5, min(2.0, float(os.getenv("KOKORO_SPEED", "1.05").strip())))
    except ValueError:
        kokoro_speed = 1.05
    vad_silence_ms = _parse_int(os.getenv("VAD_SILENCE_MS", "550"), 550, minimum=200)
    voice_max_record_seconds = _parse_int(
        os.getenv("VOICE_MAX_RECORD_SECONDS", "12"), 12, minimum=3
    )
    raw_mic = os.getenv("VOICE_MIC_INDEX", "").strip()
    try:
        voice_mic_index = int(raw_mic) if raw_mic else None
    except ValueError:
        voice_mic_index = None
    voice_mic_name = os.getenv("VOICE_MIC_NAME", "").strip()
    voice_direct_audio = _parse_bool(os.getenv("VOICE_DIRECT_AUDIO", "false"), False)

    voice_activation_mode = _clean_choice(
        os.getenv("VOICE_ACTIVATION_MODE", "wake"), VALID_ACTIVATION_MODES, "wake"
    )
    wake_backend = _clean_choice(
        os.getenv("WAKE_BACKEND", "wake_phrase"), VALID_WAKE_BACKENDS, "wake_phrase"
    )
    raw_phrases = os.getenv("WAKE_PHRASES", "").strip()
    if raw_phrases:
        wake_phrases = tuple(p.strip().lower() for p in raw_phrases.split(",") if p.strip())
    else:
        lower_name = name.lower()
        wake_phrases = (f"hey {lower_name}", f"ok {lower_name}", f"hi {lower_name}")
    try:
        wake_threshold = max(0.1, min(0.95, float(os.getenv("WAKE_THRESHOLD", "0.5").strip())))
    except ValueError:
        wake_threshold = 0.5
    wake_model_path = os.getenv("WAKE_MODEL_PATH", "").strip()
    wake_followup_seconds = _parse_int(os.getenv("WAKE_FOLLOWUP_SECONDS", "8"), 8, minimum=0)
    wake_cooldown_ms = _parse_int(os.getenv("WAKE_COOLDOWN_MS", "400"), 400, minimum=0)
    mcp_enabled = _parse_bool(os.getenv("MCP_ENABLED", "false"), False)
    mcp_config_path = Path(os.getenv("MCP_CONFIG_PATH", "mcp.json").strip() or "mcp.json")

    return Settings(
        gemini_api_key=api_key,
        llm_provider=llm_provider,
        gemini_model=model,
        fast_model=fast_model,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        ollama_keep_alive=ollama_keep_alive,
        ollama_auto_start=ollama_auto_start,
        ollama_llm_library=ollama_llm_library,
        thinking_level=thinking_level,
        deep_thinking_level=deep_thinking_level,
        fast_path_enabled=fast_path_enabled,
        stream_enabled=stream_enabled,
        assistant_name=name,
        assistant_persona=persona,
        notes_file=notes_file,
        log_file=log_file,
        max_tool_rounds=max_rounds,
        voice_hotkey=voice_hotkey,
        stt_model=stt_model,
        stt_device=stt_device,
        stt_compute_type=stt_compute_type,
        tts_provider=tts_provider,
        tts_voice=tts_voice,
        tts_rate=tts_rate,
        kokoro_voice=kokoro_voice,
        kokoro_speed=kokoro_speed,
        vad_silence_ms=vad_silence_ms,
        voice_max_record_seconds=voice_max_record_seconds,
        voice_mic_index=voice_mic_index,
        voice_mic_name=voice_mic_name,
        voice_direct_audio=voice_direct_audio,
        voice_activation_mode=voice_activation_mode,
        wake_backend=wake_backend,
        wake_phrases=wake_phrases,
        wake_threshold=wake_threshold,
        wake_model_path=wake_model_path,
        wake_followup_seconds=wake_followup_seconds,
        wake_cooldown_ms=wake_cooldown_ms,
        mcp_enabled=mcp_enabled,
        mcp_config_path=mcp_config_path,
    )
