from __future__ import annotations

from assistant.registry import ToolRegistry, ToolSpec


def _make_echo_tool(risk_level: str = "safe") -> ToolSpec:
    return ToolSpec(
        name="echo",
        description="Echoes text back.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        handler=lambda text: {"ok": True, "echo": text},
        risk_level=risk_level,  # type: ignore[arg-type]
    )


def test_declarations_format() -> None:
    registry = ToolRegistry()
    registry.register(_make_echo_tool())

    declarations = registry.declarations()
    assert declarations == [
        {
            "type": "function",
            "name": "echo",
            "description": "Echoes text back.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        }
    ]


def test_unknown_tool_returns_error() -> None:
    registry = ToolRegistry()
    result = registry.execute("does_not_exist", {})
    assert result["ok"] is False
    assert "Unknown tool" in result["error"]


def test_confirm_tool_denied_by_default_and_callback() -> None:
    registry = ToolRegistry()
    registry.register(_make_echo_tool(risk_level="confirm"))

    # No callback provided => denied
    res_no_cb = registry.execute("echo", {"text": "hi"})
    assert res_no_cb["ok"] is False
    assert res_no_cb["cancelled"] is True

    # Callback denies => cancelled
    res_denied = registry.execute("echo", {"text": "hi"}, confirm_fn=lambda name, args: False)
    assert res_denied["ok"] is False
    assert res_denied["cancelled"] is True


def test_confirm_tool_approved() -> None:
    registry = ToolRegistry()
    registry.register(_make_echo_tool(risk_level="confirm"))

    seen: list[tuple[str, dict]] = []

    def approve(name: str, args: dict) -> bool:
        seen.append((name, args))
        return True

    result = registry.execute("echo", {"text": "hi"}, confirm_fn=approve)
    assert result == {"ok": True, "echo": "hi"}
    assert seen == [("echo", {"text": "hi"})]


def test_handler_exception_is_caught() -> None:
    def boom() -> dict:
        raise RuntimeError("kaboom")

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="boom",
            description="Always fails.",
            parameters={"type": "object", "properties": {}},
            handler=boom,
        )
    )

    result = registry.execute("boom", {})
    assert result["ok"] is False
    assert "kaboom" in result["error"]


def test_invalid_arguments_returns_error() -> None:
    registry = ToolRegistry()
    registry.register(_make_echo_tool())

    result = registry.execute("echo", {"wrong": "value"})
    assert result["ok"] is False
    assert "Invalid arguments" in result["error"]
