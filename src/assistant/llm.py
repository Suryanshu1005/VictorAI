from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

TextDeltaFn = Callable[[str], None]


@dataclass
class FunctionCallData:
    type: str = "function_call"
    id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class InteractionResult:
    id: str | None
    steps: list[Any] = field(default_factory=list)
    output_text: str = ""
    ttft_ms: int | None = None


class LLMClient(Protocol):
    """Minimal protocol for backends compatible with AssistantEngine."""

    def create_interaction(
        self,
        input_payload: str | list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_instruction: str,
        previous_interaction_id: str | None = None,
        *,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> Any: ...


def _parse_json_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


class GeminiClient:
    """Adapter around the current google-genai Interactions API with streaming & thinking control."""

    def __init__(
        self,
        api_key: str,
        model: str,
        thinking_level: str = "minimal",
        stream_enabled: bool = True,
    ) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._default_model = model
        self._default_thinking_level = thinking_level
        self._stream_enabled = stream_enabled

    def create_interaction(
        self,
        input_payload: str | list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_instruction: str,
        previous_interaction_id: str | None = None,
        *,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> Any:
        chosen_model = model or self._default_model
        chosen_thinking = (
            self._default_thinking_level if thinking_level is None else thinking_level
        )

        kwargs: dict[str, Any] = {
            "model": chosen_model,
            "input": input_payload,
            "tools": tools,  # Resend tools on every turn (not persisted server-side).
            "system_instruction": system_instruction,
        }
        if chosen_thinking:
            kwargs["generation_config"] = {"thinking_level": chosen_thinking}
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id

        if self._stream_enabled and on_text_delta is not None:
            return self._stream_interaction(kwargs, on_text_delta)

        return self._client.interactions.create(**kwargs)

    def _stream_interaction(
        self,
        kwargs: dict[str, Any],
        on_text_delta: TextDeltaFn,
    ) -> InteractionResult:
        started = time.monotonic()
        first_token_ms: int | None = None
        interaction_id: str | None = None
        text_parts: list[str] = []

        # Track tool calls by event index to support parallel streamed function calls.
        calls_by_index: dict[int, dict[str, Any]] = {}
        completed_steps: list[Any] = []

        stream = self._client.interactions.create(**kwargs, stream=True)
        for event in stream:
            event_type = getattr(event, "event_type", None)

            if event_type == "interaction.created":
                interaction = getattr(event, "interaction", None)
                interaction_id = getattr(interaction, "id", interaction_id)

            elif event_type == "step.start":
                idx = getattr(event, "index", 0)
                step = getattr(event, "step", None)
                step_type = getattr(step, "type", None)
                if step_type == "function_call":
                    calls_by_index[idx] = {
                        "id": str(getattr(step, "id", "")),
                        "name": str(getattr(step, "name", "")),
                        "args_dict": _parse_json_args(getattr(step, "arguments", None)),
                        "args_buf": "",
                    }
                elif step_type == "model_output":
                    for item in getattr(step, "content", None) or []:
                        if getattr(item, "type", None) == "text":
                            chunk = getattr(item, "text", "") or ""
                            if chunk:
                                if first_token_ms is None:
                                    first_token_ms = round((time.monotonic() - started) * 1000)
                                text_parts.append(chunk)
                                on_text_delta(chunk)

            elif event_type == "step.delta":
                idx = getattr(event, "index", 0)
                delta = getattr(event, "delta", None)
                delta_type = getattr(delta, "type", None)
                if delta_type == "text":
                    chunk = getattr(delta, "text", "") or ""
                    if chunk:
                        if first_token_ms is None:
                            first_token_ms = round((time.monotonic() - started) * 1000)
                        text_parts.append(chunk)
                        on_text_delta(chunk)
                elif delta_type == "arguments_delta":
                    entry = calls_by_index.setdefault(
                        idx, {"id": "", "name": "", "args_dict": {}, "args_buf": ""}
                    )
                    entry["args_buf"] += getattr(delta, "arguments", "") or ""

            elif event_type == "interaction.completed":
                interaction = getattr(event, "interaction", None)
                if interaction is not None:
                    interaction_id = getattr(interaction, "id", interaction_id)
                    completed_steps = list(getattr(interaction, "steps", None) or [])

        # Build normalized function_call list (prefer streamed calls, fallback to completed_steps).
        steps: list[Any] = []
        if calls_by_index:
            for idx in sorted(calls_by_index.keys()):
                entry = calls_by_index[idx]
                args = (
                    _parse_json_args(entry["args_buf"])
                    if entry["args_buf"].strip()
                    else entry["args_dict"]
                )
                steps.append(
                    FunctionCallData(
                        id=entry["id"],
                        name=entry["name"],
                        arguments=args,
                    )
                )
        else:
            steps = [
                step for step in completed_steps if getattr(step, "type", None) == "function_call"
            ]

        return InteractionResult(
            id=interaction_id,
            steps=steps,
            output_text="".join(text_parts),
            ttft_ms=first_token_ms,
        )
