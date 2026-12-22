from __future__ import annotations

import json
import sys
from pathlib import Path

from assistant.mcp_client import (
    MCPManager,
    load_mcp_config,
    sanitize_schema_for_gemini,
)
from assistant.registry import ToolRegistry


def test_sanitize_schema_for_gemini_strips_unsupported_keys() -> None:
    raw = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "url": {"type": "string", "description": "Target URL", "format": "uri"},
            "items": {
                "type": "array",
                "items": {"type": "string", "default": "a"},
            },
        },
        "required": ["url"],
    }
    cleaned = sanitize_schema_for_gemini(raw)
    assert "$schema" not in cleaned
    assert "additionalProperties" not in cleaned
    assert "format" not in cleaned["properties"]["url"]
    assert "default" not in cleaned["properties"]["items"]["items"]
    assert cleaned["required"] == ["url"]


def test_load_mcp_config_skips_disabled(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "enabled_one": {
                        "command": "npx",
                        "args": ["-y", "foo"],
                        "enabled": True,
                        "allow_tools": ["browser_navigate"],
                        "confirm_tools": ["browser_evaluate"],
                    },
                    "disabled_one": {
                        "command": "npx",
                        "enabled": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_mcp_config(cfg_path)
    assert len(loaded) == 1
    assert loaded[0].name == "enabled_one"
    assert loaded[0].allow_tools == frozenset({"browser_navigate"})
    assert loaded[0].confirm_tools == frozenset({"browser_evaluate"})


def test_mcp_manager_stdio_roundtrip_and_allowlist(tmp_path: Path) -> None:
    # Spawn a tiny mock stdio MCP server in pure Python (no network or Node needed).
    server_script = tmp_path / "mock_mcp.py"
    server_script.write_text(
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "tools": [
                    {"name": "browser_navigate", "description": "Go to URL", "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"], "additionalProperties": False}},
                    {"name": "browser_evaluate", "description": "Eval JS", "inputSchema": {"type": "object", "properties": {"js": {"type": "string"}}}},
                    {"name": "ignored_tool", "description": "Should be filtered", "inputSchema": {"type": "object", "properties": {}}},
                ]
            },
        }
    elif method == "tools/call":
        name = msg["params"]["name"]
        args = msg["params"]["arguments"]
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"{name}:{args.get('url', '')}"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "mock": {
                        "command": sys.executable,
                        "args": ["-u", str(server_script)],
                        "enabled": True,
                        "allow_tools": ["browser_navigate", "browser_evaluate"],
                        "confirm_tools": ["browser_evaluate"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    reg = ToolRegistry()
    mgr = MCPManager(cfg_path)
    try:
        count = mgr.connect_all(reg)
        assert count == 2
        names = {t.name: t.risk_level for t in reg.list_tools()}
        assert names == {"browser_navigate": "safe", "browser_evaluate": "confirm"}

        res = reg.execute("browser_navigate", {"url": "https://example.com"})
        assert res["ok"] is True
        assert res["output"] == "browser_navigate:https://example.com"

        # confirm_tools entry must be denied without explicit confirmation.
        denied = reg.execute("browser_evaluate", {"js": "1+1"})
        assert denied["ok"] is False
        assert denied["cancelled"] is True
    finally:
        mgr.close()
