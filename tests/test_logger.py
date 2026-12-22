from __future__ import annotations

from pathlib import Path

import pytest

from assistant.engine import AssistantEngine
from assistant.llm import LLMResponse, ToolCall
from assistant.logger import ConversationLogger
from assistant.registry import ToolRegistry, ToolSpec
from test_engine import FakeProvider


class FailingProvider(FakeProvider):
    def send_user(self, *args, **kwargs):
        raise RuntimeError("API quota hit")


def test_logger_records_turn_reset_and_error(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "conversations.jsonl"
    logger = ConversationLogger(log_file=log_file, model="gemini-3.6-flash")

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="ping",
            description="Returns pong.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "reply": "pong"},
        )
    )

    provider = FakeProvider(
        [
            LLMResponse(interaction_id="int_1", tool_calls=[ToolCall(id="fc_1", name="ping")]),
            LLMResponse(interaction_id="int_2", text="Pong!"),
        ]
    )
    engine = AssistantEngine(
        registry=reg,
        cloud_provider=provider,
        provider_mode="gemini",
        fast_model="gemini-3.5-flash-lite",
        logger=logger,
    )

    reply = engine.handle_turn("say ping")
    assert reply == "Pong!"
    engine.reset()

    entries = logger.recent(limit=10)
    assert len(entries) == 2
    turn, reset = entries
    assert turn["event"] == "turn"
    assert turn["user"] == "say ping"
    assert turn["assistant"] == "Pong!"
    assert turn["model"] == "gemini-3.5-flash-lite"
    assert turn["route"] == "fast"
    assert turn["interaction_id"] == "int_2"
    assert isinstance(turn["duration_ms"], int)
    assert turn["tool_calls"] == [
        {"name": "ping", "args": {}, "result": {"ok": True, "reply": "pong"}}
    ]
    assert reset["event"] == "reset"
    assert reset["session_id"] == turn["session_id"]

    # Errors should also be captured before re-raising.
    failing_engine = AssistantEngine(
        registry=reg,
        cloud_provider=FailingProvider([]),
        provider_mode="gemini",
        logger=logger,
    )
    with pytest.raises(RuntimeError, match="API quota hit"):
        failing_engine.handle_turn("will fail")

    latest = logger.recent(limit=1)
    assert len(latest) == 1
    assert latest[0]["event"] == "error"
    assert latest[0]["user"] == "will fail"
    assert "API quota hit" in latest[0]["error"]


def test_logger_recent_empty_and_corrupt_line(tmp_path: Path) -> None:
    log_file = tmp_path / "conversations.jsonl"
    logger = ConversationLogger(log_file=log_file)
    assert logger.recent() == []

    log_file.write_text('not valid json\n{"event":"reset"}\n', encoding="utf-8")
    assert logger.recent(limit=5) == [{"event": "reset"}]
