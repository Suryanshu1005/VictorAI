from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

RiskLevel = Literal["safe", "confirm"]
ConfirmFn = Callable[[str, dict[str, Any]], bool]
ToolHandler = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Definition of a callable system tool exposed to the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    risk_level: RiskLevel = "safe"

    def to_declaration(self) -> dict[str, Any]:
        """Return the tool schema in Gemini Interactions API format."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Stores allowed tools, exports declarations, and enforces confirmation gating."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def declarations(self, names: set[str] | frozenset[str] | None = None) -> list[dict[str, Any]]:
        return [
            spec.to_declaration()
            for spec in self._tools.values()
            if names is None or spec.name in names
        ]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        confirm_fn: ConfirmFn | None = None,
    ) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}

        args = dict(arguments or {})

        if spec.risk_level == "confirm":
            approved = confirm_fn(name, args) if confirm_fn is not None else False
            if not approved:
                return {
                    "ok": False,
                    "cancelled": True,
                    "reason": f"User denied confirmation for '{name}'.",
                }

        try:
            return spec.handler(**args)
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for '{name}': {exc}"}
        except Exception as exc:  # pragma: no cover - defensive runtime boundary
            return {"ok": False, "error": f"Tool '{name}' failed: {exc}"}
