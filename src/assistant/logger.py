from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


class ConversationLogger:
    """Append-only JSONL logger for user prompts, tool calls, replies, and errors."""

    def __init__(self, log_file: Path, model: str = "") -> None:
        self.log_file = log_file
        self.model = model
        self.session_id = uuid.uuid4().hex[:12]

    def _append(self, record: dict[str, Any]) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "session_id": self.session_id,
            "model": self.model,
            **record,
        }
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def log_turn(
        self,
        *,
        user_text: str,
        assistant_reply: str,
        tool_calls: list[dict[str, Any]],
        interaction_id: str | None = None,
        duration_ms: int | None = None,
        ttft_ms: int | None = None,
        route: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> None:
        self._append(
            {
                "event": "turn",
                "user": user_text,
                "assistant": assistant_reply,
                "tool_calls": tool_calls,
                "interaction_id": interaction_id,
                "duration_ms": duration_ms,
                "ttft_ms": ttft_ms,
                "route": route,
                "model": model or self.model,
                "thinking_level": thinking_level,
            }
        )

    def log_error(
        self,
        *,
        user_text: str,
        error: str,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: int | None = None,
        route: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> None:
        self._append(
            {
                "event": "error",
                "user": user_text,
                "error": error,
                "tool_calls": tool_calls or [],
                "duration_ms": duration_ms,
                "route": route,
                "model": model or self.model,
                "thinking_level": thinking_level,
            }
        )

    def log_reset(self) -> None:
        self._append({"event": "reset"})

    def recent(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return up to the last `limit` parsed log entries."""
        safe_limit = max(1, min(100, int(limit)))
        if not self.log_file.exists():
            return []

        records: list[dict[str, Any]] = []
        for line in self.log_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return records[-safe_limit:]
