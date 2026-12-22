from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from assistant.engine import AssistantEngine
from assistant.llm import GeminiProvider, OllamaProvider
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
    assert len(hi.reply.split()) <= 6
    assert hi.tool_calls == []

    for ack in ("Okay.", "ok", "got it", "sounds good", "nothing"):
        res = try_local_fast_path(ack, reg, assistant_name="Victor")
        assert res is not None, f"Expected local fast path for {ack!r}"
        assert res.tool_calls == []
        assert len(res.reply.split()) <= 3

    thanks = try_local_fast_path("thanks victor!", reg, assistant_name="Victor")
    assert thanks is not None
    assert thanks.reply in {"Anytime!", "You got it!", "Happy to help!"}
    assert thanks.tool_calls == []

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


def test_gemini_provider_streaming_accumulates_text_and_parallel_calls() -> None:
    from google.genai import types

    provider = GeminiProvider.__new__(GeminiProvider)
    provider._types = types
    provider._default_model = "gemini-3.5-flash-lite"
    provider._default_thinking_level = "minimal"
    provider._stream_enabled = True
    provider._max_history = 24
    provider._contents = []
    provider._tool_cache_key = None
    provider._cached_tools = None

    seen: dict[str, Any] = {}

    def _fake_stream(model, contents, config):
        seen.update({"model": model, "contents": contents, "config": config})
        return iter(
            [
                SimpleNamespace(
                    response_id="resp_1",
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(thought=True, text="internal", function_call=None),
                                    SimpleNamespace(
                                        thought=False,
                                        text=None,
                                        function_call=SimpleNamespace(id="fc_1", name="add", args={"a": 2, "b": 5}),
                                    ),
                                    SimpleNamespace(
                                        thought=False,
                                        text=None,
                                        function_call=SimpleNamespace(id="fc_2", name="ping", args={}),
                                    ),
                                ]
                            )
                        )
                    ],
                ),
                SimpleNamespace(
                    response_id="resp_1",
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(thought=False, text="Hel", function_call=None),
                                    SimpleNamespace(thought=False, text="lo!", function_call=None),
                                ]
                            )
                        )
                    ],
                ),
            ]
        )

    provider._client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=_fake_stream))

    chunks: list[str] = []
    result = provider.send_user(
        "test",
        tools=[],
        system_instruction="sys",
        on_text_delta=chunks.append,
    )

    assert seen["model"] == "gemini-3.5-flash-lite"
    assert result.interaction_id == "resp_1"
    assert chunks == ["Hel", "lo!"]
    assert result.text == "Hello!"
    assert result.ttft_ms is not None
    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].name == "add"
    assert result.tool_calls[0].arguments == {"a": 2, "b": 5}
    assert result.tool_calls[1].name == "ping"
    assert result.tool_calls[1].arguments == {}


def test_ollama_provider_streaming_and_tool_calls(monkeypatch) -> None:
    captured_payload: dict[str, Any] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def iter_lines(self, decode_unicode: bool = True):
            yield json.dumps({"message": {"content": "Open"}})
            yield json.dumps(
                {
                    "message": {
                        "content": "ing...",
                        "tool_calls": [
                            {"function": {"name": "open_app", "arguments": {"app_name": "notepad"}}}
                        ],
                    }
                }
            )

    def _fake_post(url, json=None, stream=None, timeout=None):
        captured_payload.update({"url": url, "json": json, "stream": stream})
        return _FakeResp()

    monkeypatch.setattr("assistant.llm.requests.post", _fake_post)

    provider = OllamaProvider(model="qwen2.5:3b", stream_enabled=True)
    chunks: list[str] = []
    res = provider.send_user(
        "launch notepad please",
        tools=[
            {
                "type": "function",
                "name": "open_app",
                "description": "Open app",
                "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}},
            }
        ],
        system_instruction="sys",
        on_text_delta=chunks.append,
    )

    assert captured_payload["url"].endswith("/api/chat")
    assert captured_payload["stream"] is True
    assert captured_payload["json"]["tools"][0]["function"]["name"] == "open_app"
    assert chunks == ["Open", "ing..."]
    assert res.text == "Opening..."
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "open_app"
    assert res.tool_calls[0].arguments == {"app_name": "notepad"}


def test_engine_records_local_route_meta() -> None:
    class NeverCalledProvider:
        def reset(self) -> None:
            pass

        def is_available(self) -> bool:
            return True

        def send_user(self, *args, **kwargs):
            raise AssertionError("LLM should not be called on local fast path")

        def send_tool_results(self, *args, **kwargs):
            raise AssertionError("LLM should not be called on local fast path")

    engine = AssistantEngine(
        registry=_make_registry(),
        cloud_provider=NeverCalledProvider(),
        provider_mode="hybrid",
        fast_path_enabled=True,
    )
    reply = engine.handle_turn("hi dude")
    assert len(reply.split()) <= 6
    assert engine.last_turn_meta is not None
    assert engine.last_turn_meta.route == "local"
    assert engine.last_turn_meta.duration_ms < 500
