from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant.registry import ToolRegistry, ToolSpec

_ALLOWED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {"type", "description", "properties", "required", "enum", "items"}
)


def sanitize_schema_for_gemini(schema: Any) -> dict[str, Any]:
    """Strip JSON-Schema fields unsupported by Gemini FunctionDeclaration."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key not in _ALLOWED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(val, dict):
            cleaned["properties"] = {
                str(k): sanitize_schema_for_gemini(v) for k, v in val.items()
            }
        elif key == "items" and isinstance(val, dict):
            cleaned["items"] = sanitize_schema_for_gemini(val)
        elif key == "required" and isinstance(val, list):
            cleaned["required"] = [str(item) for item in val]
        elif key == "enum" and isinstance(val, list):
            cleaned["enum"] = list(val)
        else:
            cleaned[key] = val

    if "type" not in cleaned and "properties" in cleaned:
        cleaned["type"] = "object"
    if cleaned.get("type") == "object" and "properties" not in cleaned:
        cleaned["properties"] = {}
    return cleaned


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    allow_tools: frozenset[str] = field(default_factory=frozenset)
    confirm_tools: frozenset[str] = field(default_factory=frozenset)
    max_output_chars: int = 10_000


def load_mcp_config(config_path: Path = Path("mcp.json")) -> list[MCPServerConfig]:
    """Load enabled MCP stdio servers from `mcp.json`."""
    if not config_path.is_file():
        return []
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    servers_map = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers_map, dict):
        return []

    configs: list[MCPServerConfig] = []
    for name, entry in servers_map.items():
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        command = str(entry.get("command") or "").strip()
        if not command:
            continue
        args = [str(a) for a in (entry.get("args") or [])]
        env = {str(k): str(v) for k, v in (entry.get("env") or {}).items()}
        allow_tools = frozenset(str(t) for t in (entry.get("allow_tools") or []))
        confirm_tools = frozenset(str(t) for t in (entry.get("confirm_tools") or []))
        try:
            max_chars = max(500, int(entry.get("max_output_chars", 10_000)))
        except (TypeError, ValueError):
            max_chars = 10_000
        configs.append(
            MCPServerConfig(
                name=str(name),
                command=command,
                args=args,
                env=env,
                enabled=True,
                allow_tools=allow_tools,
                confirm_tools=confirm_tools,
                max_output_chars=max_chars,
            )
        )
    return configs


class StdioMCPClient:
    """Minimal pure-stdlib JSON-RPC 2.0 MCP client over stdio (no extra Python deps)."""

    def __init__(self, config: MCPServerConfig, *, init_timeout: float = 30.0) -> None:
        self._config = config
        self._init_timeout = init_timeout
        self._proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_id = 1
        self._closed = False

    @property
    def name(self) -> str:
        return self._config.name

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        resolved = shutil.which(self._config.command)
        if resolved is None:
            raise FileNotFoundError(
                f"MCP server '{self._config.name}' command not found: '{self._config.command}'."
            )
        env = os.environ.copy()
        env.update(self._config.env)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self._closed = False
        self._proc = subprocess.Popen(
            [resolved, *self._config.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        self._reader = threading.Thread(
            target=self._read_loop,
            name=f"mcp-{self._config.name}",
            daemon=True,
        )
        self._reader.start()

        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "VictorAI", "version": "0.2.0"},
            },
            timeout=self._init_timeout,
        )
        self._notify("notifications/initialized", {})

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            text = line.strip()
            if not text or not text.startswith("{"):
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            req_id = msg.get("id")
            if isinstance(req_id, int):
                with self._lock:
                    waiter = self._pending.pop(req_id, None)
                if waiter is not None:
                    waiter.put(msg)

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError(f"MCP server '{self._config.name}' is not running.")
        data = json.dumps(payload) + "\n"
        with self._lock:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(
        self, method: str, params: dict[str, Any], *, timeout: float = 30.0
    ) -> dict[str, Any]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = waiter

        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        try:
            msg = waiter.get(timeout=timeout)
        except queue.Empty as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(
                f"MCP server '{self._config.name}' timed out on '{method}' ({timeout}s)."
            ) from exc

        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"MCP '{method}' error: {detail}")
        return msg.get("result") or {}

    def list_tools(self, *, timeout: float = 20.0) -> list[dict[str, Any]]:
        result = self._request("tools/list", {}, timeout=timeout)
        tools = result.get("tools")
        return list(tools) if isinstance(tools, list) else []

    def call_tool(
        self, name: str, arguments: dict[str, Any], *, timeout: float = 45.0
    ) -> dict[str, Any]:
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments},
            timeout=timeout,
        )
        is_error = bool(result.get("isError", False))
        content = result.get("content") or []
        parts: list[str] = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item, dict) and item.get("type") == "image":
                    parts.append("[image omitted]")
        text = "\n".join(p for p in parts if p).strip()
        truncated = False
        limit = self._config.max_output_chars
        if len(text) > limit:
            text = text[:limit].rstrip() + "\n... [truncated]"
            truncated = True
        out: dict[str, Any] = {"ok": not is_error, "output": text or "(no output)"}
        if truncated:
            out["truncated"] = True
        if is_error:
            out["error"] = text or "MCP tool returned an error."
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _make_mcp_handler(client: StdioMCPClient, tool_name: str):
    def _handler(**kwargs: Any) -> dict[str, Any]:
        try:
            return client.call_tool(tool_name, kwargs)
        except Exception as exc:
            return {"ok": False, "error": f"MCP tool '{tool_name}' failed: {exc}"}

    return _handler


class MCPManager:
    """Connects configured MCP servers and registers their tools into a ToolRegistry."""

    def __init__(self, config_path: Path = Path("mcp.json")) -> None:
        self._config_path = config_path
        self._clients: list[StdioMCPClient] = []
        self.registered_tools: list[str] = []

    def connect_all(self, registry: ToolRegistry) -> int:
        configs = load_mcp_config(self._config_path)
        total = 0
        for cfg in configs:
            client = StdioMCPClient(cfg)
            try:
                client.start()
                raw_tools = client.list_tools()
            except Exception as exc:
                print(f"  [mcp] Failed to start '{cfg.name}': {exc}")
                client.close()
                continue

            self._clients.append(client)
            added = 0
            for tool in raw_tools:
                name = str(tool.get("name") or "").strip()
                if not name:
                    continue
                if cfg.allow_tools and name not in cfg.allow_tools:
                    continue
                desc = str(tool.get("description") or f"MCP tool '{name}' from {cfg.name}.")
                params = sanitize_schema_for_gemini(tool.get("inputSchema"))
                risk = "confirm" if name in cfg.confirm_tools else "safe"
                registry.register(
                    ToolSpec(
                        name=name,
                        description=desc,
                        parameters=params,
                        handler=_make_mcp_handler(client, name),
                        risk_level=risk,
                    )
                )
                self.registered_tools.append(name)
                added += 1
            total += added
            print(f"  [mcp] Connected '{cfg.name}' ({added} tools).")
        return total

    def close(self) -> None:
        for client in self._clients:
            client.close()
        self._clients.clear()
