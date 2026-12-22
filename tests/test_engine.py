from __future__ import annotations

from typing import Any

from assistant.engine import AssistantEngine
from assistant.llm import LLMResponse, ToolCall, ToolResult
from assistant.registry import ToolRegistry, ToolSpec


class FakeProvider:
    def __init__(self, responses: list[LLMResponse], available: bool = True) -> None:
        self._responses = list(responses)
        self._available = available
        self.calls: list[dict[str, Any]] = []
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def is_available(self) -> bool:
        return self._available

    def send_user(
        self,
        text: str,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta=None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "kind": "user",
                "text": text,
                "tools": tools,
                "system_instruction": system_instruction,
                "model": model,
                "thinking_level": thinking_level,
            }
        )
        return self._responses.pop(0)

    def send_tool_results(
        self,
        results: list[ToolResult],
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta=None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "kind": "tool_results",
                "results": results,
                "tools": tools,
                "system_instruction": system_instruction,
                "model": model,
                "thinking_level": thinking_level,
            }
        )
        return self._responses.pop(0)


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="add",
            description="Adds two numbers.",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            handler=lambda a, b: {"ok": True, "sum": a + b},
        )
    )
    reg.register(
        ToolSpec(
            name="ping",
            description="Returns pong.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "reply": "pong"},
        )
    )
    reg.register(
        ToolSpec(
            name="get_cleanup_candidates",
            description="Heavy storage tool.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "candidates": []},
        )
    )
    return reg


def test_direct_text_response_and_reset() -> None:
    cloud = FakeProvider([LLMResponse(text="Hello!", interaction_id="int_1")])
    local = FakeProvider([], available=False)
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        local_provider=local,
        provider_mode="gemini",
        fast_path_enabled=False,
    )

    reply = engine.handle_turn("tell me something cool")
    assert reply == "Hello!"
    assert engine.last_turn_meta is not None
    assert engine.last_turn_meta.route == "fast"
    assert len(cloud.calls) == 1

    engine.reset()
    assert cloud.reset_count == 1
    assert local.reset_count == 1


def test_single_tool_call_and_parallel_calls() -> None:
    cloud = FakeProvider(
        [
            LLMResponse(
                text="",
                interaction_id="int_1",
                tool_calls=[
                    ToolCall(id="fc_1", name="add", arguments={"a": 2, "b": 3}),
                    ToolCall(id="fc_2", name="ping", arguments={}),
                ],
            ),
            LLMResponse(text="Sum is 5 and pong!", interaction_id="int_2"),
        ]
    )
    events: list[tuple[str, dict, dict]] = []
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="gemini",
    )

    reply = engine.handle_turn(
        "add 2 and 3 and ping",
        on_tool_event=lambda name, args, res: events.append((name, args, res)),
    )
    assert reply == "Sum is 5 and pong!"
    assert events == [
        ("add", {"a": 2, "b": 3}, {"ok": True, "sum": 5}),
        ("ping", {}, {"ok": True, "reply": "pong"}),
    ]
    followup = cloud.calls[1]
    assert followup["kind"] == "tool_results"
    assert len(followup["results"]) == 2
    assert followup["results"][0].result == {"ok": True, "sum": 5}
    assert followup["results"][1].result == {"ok": True, "reply": "pong"}


def test_max_tool_rounds_stops_loop() -> None:
    cloud = FakeProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="fc_1", name="ping")]),
            LLMResponse(tool_calls=[ToolCall(id="fc_2", name="ping")]),
            LLMResponse(tool_calls=[ToolCall(id="fc_3", name="ping")]),
        ]
    )
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="gemini",
        max_tool_rounds=2,
    )
    reply = engine.handle_turn("loop forever")
    assert "max tool-call limit" in reply
    assert len(cloud.calls) == 3


def test_hybrid_routes_simple_to_local_with_compact_tools_and_deep_to_cloud() -> None:
    local = FakeProvider([LLMResponse(text="Local answer")], available=True)
    cloud = FakeProvider([LLMResponse(text="Deep cloud answer")], available=True)
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        local_provider=local,
        provider_mode="hybrid",
        local_tool_names=frozenset({"add", "ping"}),
    )

    reply_simple = engine.handle_turn("add two numbers for me")
    assert reply_simple == "Local answer"
    assert engine.last_turn_meta is not None
    assert engine.last_turn_meta.route == "local_llm"
    # Compact tool subset excludes heavy storage tool.
    local_tool_names = {t["name"] for t in local.calls[0]["tools"]}
    assert local_tool_names == {"add", "ping"}

    reply_deep = engine.handle_turn("I need to clear my C drive")
    assert reply_deep == "Deep cloud answer"
    assert engine.last_turn_meta.route == "deep"
    cloud_tool_names = {t["name"] for t in cloud.calls[0]["tools"]}
    assert "get_cleanup_candidates" in cloud_tool_names


def test_hybrid_falls_back_to_gemini_when_ollama_unavailable_or_errors() -> None:
    local_down = FakeProvider([], available=False)
    cloud = FakeProvider(
        [
            LLMResponse(text="Fallback 1"),
            LLMResponse(text="Fallback 2"),
        ]
    )
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        local_provider=local_down,
        provider_mode="hybrid",
    )

    assert engine.handle_turn("jot down a reminder") == "Fallback 1"
    assert engine.last_turn_meta is not None
    assert engine.last_turn_meta.route == "fast"
    assert engine.last_turn_meta.fallback_note is not None

    class ExplodingLocal(FakeProvider):
        def send_user(self, *args, **kwargs):
            raise ConnectionError("Ollama died")

    engine2 = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        local_provider=ExplodingLocal([], available=True),
        provider_mode="hybrid",
    )
    assert engine2.handle_turn("save a note") == "Fallback 2"
    assert engine2.last_turn_meta is not None
    assert engine2.last_turn_meta.fallback_note is not None
    assert "ConnectionError" in engine2.last_turn_meta.fallback_note


def test_cross_provider_memory_handoff() -> None:
    reg = _registry()
    local = FakeProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="lc_1", name="add", arguments={"a": 4, "b": 6})]),
            LLMResponse(text="That equals 10."),
        ],
        available=True,
    )
    cloud = FakeProvider([LLMResponse(text="Earlier I called add(a=4, b=6) and got 10.")], available=True)

    engine = AssistantEngine(
        registry=reg,
        cloud_provider=cloud,
        local_provider=local,
        provider_mode="hybrid",
        local_tool_names=frozenset({"add", "ping"}),
    )

    assert engine.handle_turn("add 4 and 6") == "That equals 10."
    assert engine.last_turn_meta is not None and engine.last_turn_meta.route == "local_llm"

    # Next turn contains deep keyword ("why"), switching local_llm -> deep cloud.
    reply = engine.handle_turn("why did you add those numbers?")
    assert "add(a=4, b=6)" in reply
    handed_off_prompt = cloud.calls[0]["text"]
    assert "add(a=4, b=6)" in handed_off_prompt
    assert "That equals 10." in handed_off_prompt


def test_anti_stall_guard_nudges_model_to_call_tool() -> None:
    local = FakeProvider(
        [
            LLMResponse(text="Let me check the system status for you."),
            LLMResponse(tool_calls=[ToolCall(id="lc_1", name="ping", arguments={})]),
            LLMResponse(text="All good — pong!"),
        ],
        available=True,
    )
    engine = AssistantEngine(
        registry=_registry(),
        local_provider=local,
        provider_mode="ollama",
        fast_path_enabled=False,
    )
    reply = engine.handle_turn("What is going on?")
    assert reply == "All good — pong!"
    assert len(local.calls) == 3
    assert "actually call the right tool" in local.calls[1]["text"]


def test_handle_audio_turn_calls_tool_and_skips_no_speech_log(tmp_path: Path) -> None:
    from assistant.logger import ConversationLogger

    class AudioFakeProvider(FakeProvider):
        def __init__(self, responses: list[LLMResponse]) -> None:
            super().__init__(responses)
            self.audio_calls: list[dict] = []

        def send_audio(self, audio_bytes: bytes, *, mime_type: str = "audio/mp3", prompt: str = "", **kwargs) -> LLMResponse:
            self.audio_calls.append({"bytes": audio_bytes, "mime": mime_type, "prompt": prompt})
            return self._responses.pop(0)

    logger = ConversationLogger(log_file=tmp_path / "conv.jsonl", model="test-model")
    cloud = AudioFakeProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="ac_1", name="add", arguments={"a": 2, "b": 3})]),
            LLMResponse(text="It's 5."),
            LLMResponse(text="[NO_SPEECH]"),
        ]
    )
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="hybrid",
        logger=logger,
    )
    assert engine.supports_direct_audio() is True

    reply = engine.handle_audio_turn(b"fake-mp3", mime_type="audio/mp3")
    assert reply == "It's 5."
    assert engine.last_turn_meta is not None and engine.last_turn_meta.route == "direct_audio"
    assert len(cloud.audio_calls) == 1
    assert len(logger.recent()) == 1

    # Pure noise should NOT be logged as a turn.
    assert engine.handle_audio_turn(b"noise", mime_type="audio/mp3") == "[NO_SPEECH]"
    assert len(logger.recent()) == 1
