from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

VALID_THINKING_LEVELS = {"minimal", "low", "medium", "high"}


def _clean_thinking_level(raw: str, default: str) -> str:
    value = raw.strip().lower()
    if value in {"off", "none", "default"}:
        return ""
    if value in VALID_THINKING_LEVELS:
        return value
    return default


def _parse_bool(raw: str, default: bool) -> bool:
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str = "gemini-3.6-flash"
    fast_model: str = "gemini-3.5-flash-lite"
    thinking_level: str = "minimal"
    deep_thinking_level: str = "low"
    fast_path_enabled: bool = True
    stream_enabled: bool = True
    assistant_name: str = "Jarvis"
    notes_file: Path = Path("data/notes.md")
    log_file: Path = Path("data/conversations.jsonl")
    max_tool_rounds: int = 10


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from `.env` (if present) and process environment."""
    load_dotenv(dotenv_path=env_path)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
    fast_model = (
        os.getenv("FAST_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    thinking_level = _clean_thinking_level(os.getenv("THINKING_LEVEL", "minimal"), "minimal")
    deep_thinking_level = _clean_thinking_level(os.getenv("DEEP_THINKING_LEVEL", "low"), "low")
    fast_path_enabled = _parse_bool(os.getenv("FAST_PATH_ENABLED", "true"), True)
    stream_enabled = _parse_bool(os.getenv("STREAM_ENABLED", "true"), True)
    name = os.getenv("ASSISTANT_NAME", "Jarvis").strip() or "Jarvis"
    notes_file = Path(os.getenv("NOTES_FILE", "data/notes.md").strip() or "data/notes.md")
    log_file = Path(
        os.getenv("LOG_FILE", "data/conversations.jsonl").strip() or "data/conversations.jsonl"
    )

    raw_rounds = os.getenv("MAX_TOOL_ROUNDS", "10").strip()
    try:
        max_rounds = max(1, int(raw_rounds))
    except ValueError:
        max_rounds = 10

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        fast_model=fast_model,
        thinking_level=thinking_level,
        deep_thinking_level=deep_thinking_level,
        fast_path_enabled=fast_path_enabled,
        stream_enabled=stream_enabled,
        assistant_name=name,
        notes_file=notes_file,
        log_file=log_file,
        max_tool_rounds=max_rounds,
    )
