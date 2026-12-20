from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from assistant.engine import AssistantEngine
from assistant.llm import GeminiClient
from assistant.registry import ToolRegistry, ToolSpec
from assistant.router import choose_model_route, try_local_fast_path


def _make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    state = {"volume": 50, "muted": False}

    reg.register(
        ToolSpec(
            name="get_volume",
            description="Get volume",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "volume_percent": state["volume"], "muted": state["muted"]},
        )
    )
    reg.register(
        ToolSpec(
            name="set_volume",
            description="Set volume",
            parameters={"type": "object", "properties": {"level": {"type": "integer"}}},
            handler=lambda level: (state.__setitem__("volume", level) or {"ok": True, "volume_percent": state["volume"], "muted": state["muted"]}),
        )
    )
    reg.register(
        ToolSpec(
            name="toggle_mute",
            description="Toggle mute",
            parameters={"type": "object", "properties": {}},
            handler=lambda: (state.__setitem__("muted", not state["muted"]) or {"ok": True, "volume_percent": state["volume"], "muted": state["muted"]}),
        )
    )
    reg.register(
        ToolSpec(
            name="open_app",
            description="Open app",
            parameters={"type": "object", "properties": {"app_name": {"type": "string"}}},
            handler=lambda app_name: {"ok": True, "launched": app_name.lower()},
        )
    )
    reg.register(
        ToolSpec(
            name="lock_workstation",
            description="Lock PC",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "action": "workstation_locked"},
            risk_level="confirm",
        )
    )
    return reg


def test_local_fast_path_greeting_and_commands() -> None:
    reg = _make_registry()

    hi = try_local_fast_path("Hi dude", reg, assistant_name="Jarvis")
    assert hi is not None
    assert "Jarvis" in hi.reply
    assert hi.tool_calls == []

    vol = try_local_fast_path("set volume to 35%", reg, assistant_name="Jarvis")
    assert vol is not None
    assert "35%" in vol.reply

    mute1 = try_local_fast_path("mute", reg, assistant_name="Jarvis")
    assert mute1 is not None
    assert mute1.reply == "Muted."

    mute2 = try_local_fast_path("mute", reg, assistant_name="Jarvis")
    assert mute2 is not None
    assert mute2.reply == "Already muted."

    opened = try_local_fast_path("open notepad", reg, assistant_name="Jarvis")
    assert opened is not None
    assert "notepad" in opened.reply.lower()

    # Confirmation gate must still apply on local fast path!
    locked_denied = try_local_fast_path(
        "lock my computer", reg, assistant_name="Jarvis", confirm_fn=lambda n, a: False
    )
    assert locked_denied is not None
    assert "Cancelled" in locked_denied.reply

    # Complex query must fall through to LLM.
    assert try_local_fast_path("I need to clear my C drive", reg, assistant_name="Jarvis") is None


def test_choose_model_route() -> None:
    fast = choose_model_route(
        "save a note to buy milk",
        fast_model="gemini-3.5-flash-lite",
        deep_model="gemini-3.6-flash",
        fast_thinking="minimal",
        deep_thinking="low",
    )
    assert fast.tier == "fast"
    assert fast.model == "gemini-3.5-flash-lite"
    assert fast.thinking_level == "minimal"

    deep = choose_model_route(
        "I need to clear my C drive and rank safe caches",
        fast_model="gemini-3.5-flash-lite",
        deep_model="gemini-3.6-flash",
        fast_thinking="minimal",
        deep_thinking="low",
    )
    assert deep.tier == "deep"
    assert deep.model == "gemini-3.6-flash"
    assert deep.thinking_level == "low"


@dataclass
class _FakeEvent:
    event_type: str
    index: int = 0
    interaction: Any = None
    step: Any = None
    delta: Any = None


def test_gemini_client_streaming_accumulates_text_and_parallel_calls() -> None:
    # Build a GeminiClient without touching real network credentials.
    client = GeminiClient.__new__(GeminiClient)
    client._default_model = "gemini-3.5-flash-lite"
    client._default_thinking_level = "minimal"
    client._stream_enabled = True

    seen_kwargs: dict[str, Any] = {}

    def _fake_create(**kwargs):
        seen_kwargs.update(kwargs)
        return iter(
            [
                _FakeEvent("interaction.created", interaction=SimpleNamespace(id="int_s1")),
                _FakeEvent(
                    "step.start",
                    index=0,
                    step=SimpleNamespace(type="function_call", id="fc_1", name="add", arguments=None),
                ),
                _FakeEvent(
                    "step.delta",
                    index=0,
                    delta=SimpleNamespace(type="arguments_delta", arguments='{"a": 2,'),
                ),
                _FakeEvent(
                    "step.delta",
                    index=0,
                    delta=SimpleNamespace(type="arguments_delta", arguments=' "b": 5}'),
                ),
                _FakeEvent(
                    "step.start",
                    index=1,
                    step=SimpleNamespace(type="function_call", id="fc_2", name="ping", arguments={}),
                ),
                _FakeEvent(
                    "step.delta",
                    index=2,
                    delta=SimpleNamespace(type="text", text="Hel"),
                ),
                _FakeEvent(
                    "step.delta",
                    index=2,
                    delta=SimpleNamespace(type="text", text="lo!"),
                ),
            ]
        )

    client._client = SimpleNamespace(interactions=SimpleNamespace(create=_fake_create))

    chunks: list[str] = []
    result = client.create_interaction(
        input_payload="test",
        tools=[],
        system_instruction="sys",
        on_text_delta=chunks.append,
    )

    assert seen_kwargs["stream"] is True
    assert seen_kwargs["generation_config"] == {"thinking_level": "minimal"}
    assert result.id == "int_s1"
    assert chunks == ["Hel", "lo!"]
    assert result.output_text == "Hello!"
    assert result.ttft_ms is not None
    assert len(result.steps) == 2
    assert result.steps[0].name == "add"
    assert result.steps[0].arguments == {"a": 2, "b": 5}
    assert result.steps[1].name == "ping"
    assert result.steps[1].arguments == {}


def test_engine_records_local_route_meta() -> None:
    class NeverCalledLLM:
        def create_interaction(self, **kwargs):
            raise AssertionError("LLM should not be called on local fast path")

    engine = AssistantEngine(
        llm=NeverCalledLLM(),
        registry=_make_registry(),
        fast_path_enabled=True,
    )
    reply = engine.handle_turn("hi dude")
    assert "Jarvis" in reply
    assert engine.last_turn_meta is not None
    assert engine.last_turn_meta.route == "local"
    assert engine.last_turn_meta.duration_ms < 500
