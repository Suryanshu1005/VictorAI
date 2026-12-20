from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from assistant.engine import AssistantEngine
from assistant.registry import ToolRegistry, ToolSpec


@dataclass
class FakeStep:
    type: str
    id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    text: str = ""


@dataclass
class FakeInteraction:
    id: str
    steps: list[FakeStep] = field(default_factory=list)
    output_text: str | None = None


class FakeLLM:
    def __init__(self, responses: list[FakeInteraction]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create_interaction(
        self,
        input_payload: str | list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_instruction: str,
        previous_interaction_id: str | None = None,
    ) -> FakeInteraction:
        self.calls.append(
            {
                "input": input_payload,
                "tools": tools,
                "system_instruction": system_instruction,
                "previous_interaction_id": previous_interaction_id,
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
    return reg


def test_direct_text_response() -> None:
    llm = FakeLLM([FakeInteraction(id="int_1", output_text="Hello!")])
    engine = AssistantEngine(llm=llm, registry=_registry(), fast_path_enabled=False)

    reply = engine.handle_turn("tell me something cool")
    assert reply == "Hello!"
    assert engine.last_interaction_id == "int_1"
    assert len(llm.calls) == 1
    assert llm.calls[0]["previous_interaction_id"] is None

    engine.reset()
    assert engine.last_interaction_id is None


def test_single_tool_call_resends_tools_and_previous_id() -> None:
    llm = FakeLLM(
        [
            FakeInteraction(
                id="int_1",
                steps=[FakeStep(type="function_call", id="fc_1", name="add", arguments={"a": 2, "b": 3})],
            ),
            FakeInteraction(id="int_2", output_text="2 + 3 is 5."),
        ]
    )
    events: list[tuple[str, dict, dict]] = []
    engine = AssistantEngine(llm=llm, registry=_registry())

    reply = engine.handle_turn(
        "add 2 and 3",
        on_tool_event=lambda name, args, res: events.append((name, args, res)),
    )
    assert reply == "2 + 3 is 5."
    assert engine.last_interaction_id == "int_2"
    assert events == [("add", {"a": 2, "b": 3}, {"ok": True, "sum": 5})]

    followup = llm.calls[1]
    assert followup["previous_interaction_id"] == "int_1"
    assert len(followup["tools"]) == 2  # tools must be resent on follow-up
    payload = followup["input"]
    assert payload[0]["type"] == "function_result"
    assert payload[0]["call_id"] == "fc_1"
    assert json.loads(payload[0]["result"][0]["text"]) == {"ok": True, "sum": 5}


def test_parallel_tool_calls_in_one_turn() -> None:
    llm = FakeLLM(
        [
            FakeInteraction(
                id="int_1",
                steps=[
                    FakeStep(type="function_call", id="fc_1", name="add", arguments={"a": 1, "b": 4}),
                    FakeStep(type="function_call", id="fc_2", name="ping", arguments={}),
                ],
            ),
            FakeInteraction(id="int_2", output_text="Sum is 5 and pong!"),
        ]
    )
    engine = AssistantEngine(llm=llm, registry=_registry())
    reply = engine.handle_turn("do both")

    assert reply == "Sum is 5 and pong!"
    results = llm.calls[1]["input"]
    assert len(results) == 2
    assert results[0]["call_id"] == "fc_1"
    assert results[1]["call_id"] == "fc_2"


def test_max_tool_rounds_stops_loop() -> None:
    llm = FakeLLM(
        [
            FakeInteraction(
                id="int_1",
                steps=[FakeStep(type="function_call", id="fc_1", name="ping")],
            ),
            FakeInteraction(
                id="int_2",
                steps=[FakeStep(type="function_call", id="fc_2", name="ping")],
            ),
            FakeInteraction(
                id="int_3",
                steps=[FakeStep(type="function_call", id="fc_3", name="ping")],
            ),
        ]
    )
    engine = AssistantEngine(llm=llm, registry=_registry(), max_tool_rounds=2)
    reply = engine.handle_turn("loop forever")

    assert "max tool-call limit" in reply
    assert len(llm.calls) == 3
