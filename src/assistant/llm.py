from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

TextDeltaFn = Callable[[str], None]


@dataclass(frozen=True)
class ToolCall:
    """Provider-agnostic tool call request emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Provider-agnostic tool execution result sent back to an LLM."""

    call_id: str
    name: str
    result: dict[str, Any]


@dataclass
class LLMResponse:
    """Provider-agnostic response returned by any LLMProvider."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    interaction_id: str | None = None
    ttft_ms: int | None = None


class LLMProvider(Protocol):
    """Unified interface for cloud and local LLM backends (owns its own history)."""

    def reset(self) -> None: ...

    def is_available(self) -> bool: ...

    def send_user(
        self,
        text: str,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse: ...

    def send_tool_results(
        self,
        results: list[ToolResult],
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse: ...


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


class GeminiProvider:
    """Low-latency google-genai provider using models.generate_content (client-side history)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.6-flash",
        thinking_level: str = "minimal",
        stream_enabled: bool = True,
        max_history_contents: int = 24,
    ) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._default_model = model
        self._default_thinking_level = thinking_level
        self._stream_enabled = stream_enabled
        self._max_history = max(6, max_history_contents)
        self._contents: list[Any] = []
        self._tool_cache_key: tuple[str, ...] | None = None
        self._cached_tools: list[Any] | None = None

    def reset(self) -> None:
        self._contents.clear()

    def is_available(self) -> bool:
        return True

    def _trim_history(self) -> None:
        if len(self._contents) <= self._max_history:
            return
        trimmed = self._contents[-self._max_history :]
        # Start on a normal user text turn so function_call / function_response stay paired.
        for idx, item in enumerate(trimmed):
            role = getattr(item, "role", None)
            parts = getattr(item, "parts", None) or []
            if role == "user" and any(getattr(p, "text", None) for p in parts):
                self._contents = trimmed[idx:]
                return
        self._contents = trimmed

    def _build_tools(self, tools: list[dict[str, Any]]) -> list[Any] | None:
        if not tools:
            return None
        key = tuple(t["name"] for t in tools)
        if self._tool_cache_key == key and self._cached_tools is not None:
            return self._cached_tools

        types = self._types
        declarations = [
            types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("parameters", {"type": "object", "properties": {}}),
            )
            for t in tools
        ]
        built = [types.Tool(function_declarations=declarations)]
        self._tool_cache_key = key
        self._cached_tools = built
        return built

    def _build_config(
        self,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        thinking_level: str | None,
    ) -> Any:
        types = self._types
        chosen_thinking = (
            self._default_thinking_level if thinking_level is None else thinking_level
        )
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        built_tools = self._build_tools(tools)
        if built_tools is not None:
            cfg_kwargs["tools"] = built_tools
        if chosen_thinking:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=chosen_thinking)
            if chosen_thinking == "minimal":
                cfg_kwargs["max_output_tokens"] = 150
        return types.GenerateContentConfig(**cfg_kwargs)

    def send_user(
        self,
        text: str,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse:
        types = self._types
        self._contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))
        self._trim_history()
        return self._invoke(
            tools=tools,
            system_instruction=system_instruction,
            model=model,
            thinking_level=thinking_level,
            on_text_delta=on_text_delta,
        )

    def send_audio(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/mp3",
        prompt: str = (
            "Listen to the user's spoken command. If it is empty or pure background noise, "
            "reply with exactly [NO_SPEECH]. Otherwise act on it now—call the matching tool "
            "if needed—and give your short spoken reply."
        ),
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse:
        """Send an inline audio command straight to Gemini with tool declarations."""
        types = self._types
        self._contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
            )
        )
        self._trim_history()
        return self._invoke(
            tools=tools,
            system_instruction=system_instruction,
            model=model,
            thinking_level=thinking_level,
            on_text_delta=on_text_delta,
        )

    def send_tool_results(
        self,
        results: list[ToolResult],
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse:
        types = self._types
        parts = [
            types.Part.from_function_response(name=item.name, response=item.result)
            for item in results
        ]
        self._contents.append(types.Content(role="user", parts=parts))
        return self._invoke(
            tools=tools,
            system_instruction=system_instruction,
            model=model,
            thinking_level=thinking_level,
            on_text_delta=on_text_delta,
        )

    def describe_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        *,
        model: str | None = None,
        thinking_level: str | None = None,
    ) -> str:
        """Stateless single-shot Gemini Vision call (keeps screenshots out of chat history)."""
        types = self._types
        chosen_model = model or self._default_model
        chosen_thinking = (
            self._default_thinking_level if thinking_level is None else thinking_level
        )
        cfg_kwargs: dict[str, Any] = {"max_output_tokens": 250}
        if chosen_thinking:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=chosen_thinking)
        config = types.GenerateContentConfig(**cfg_kwargs)
        raw = self._client.models.generate_content(
            model=chosen_model,
            contents=[
                types.Part.from_text(text=prompt),
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            ],
            config=config,
        )
        return (getattr(raw, "text", None) or "").strip()

    def _invoke(
        self,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None,
        thinking_level: str | None,
        on_text_delta: TextDeltaFn | None,
    ) -> LLMResponse:
        chosen_model = model or self._default_model
        config = self._build_config(
            tools=tools,
            system_instruction=system_instruction,
            thinking_level=thinking_level,
        )

        if self._stream_enabled and on_text_delta is not None:
            return self._stream_generate(chosen_model, config, on_text_delta)

        raw = self._client.models.generate_content(
            model=chosen_model,
            contents=self._contents,
            config=config,
        )
        candidates = getattr(raw, "candidates", None) or []
        content = getattr(candidates[0], "content", None) if candidates else None
        if content is not None:
            self._contents.append(content)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(getattr(content, "parts", None) or []):
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if part_text:
                text_parts.append(part_text)
            fc = getattr(part, "function_call", None)
            if fc is not None and getattr(fc, "name", None):
                tool_calls.append(
                    ToolCall(
                        id=str(getattr(fc, "id", None) or f"gc_{idx}"),
                        name=str(fc.name),
                        arguments=_parse_json_args(getattr(fc, "args", None)),
                    )
                )

        return LLMResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            interaction_id=getattr(raw, "response_id", None),
        )

    def _stream_generate(
        self,
        model: str,
        config: Any,
        on_text_delta: TextDeltaFn,
    ) -> LLMResponse:
        started = time.monotonic()
        first_token_ms: int | None = None
        text_parts: list[str] = []
        model_parts: list[Any] = []
        tool_calls: list[ToolCall] = []
        response_id: str | None = None

        stream = self._client.models.generate_content_stream(
            model=model,
            contents=self._contents,
            config=config,
        )
        for chunk in stream:
            if response_id is None:
                response_id = getattr(chunk, "response_id", None)
            candidates = getattr(chunk, "candidates", None) or []
            if not candidates:
                continue
            content = getattr(candidates[0], "content", None)
            for part in getattr(content, "parts", None) or []:
                model_parts.append(part)
                if getattr(part, "thought", False):
                    continue
                part_text = getattr(part, "text", None)
                if part_text:
                    if first_token_ms is None:
                        first_token_ms = round((time.monotonic() - started) * 1000)
                    text_parts.append(part_text)
                    on_text_delta(part_text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append(
                        ToolCall(
                            id=str(getattr(fc, "id", None) or f"gc_{len(tool_calls)}"),
                            name=str(fc.name),
                            arguments=_parse_json_args(getattr(fc, "args", None)),
                        )
                    )

        if model_parts:
            self._contents.append(self._types.Content(role="model", parts=model_parts))

        return LLMResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            interaction_id=response_id,
            ttft_ms=first_token_ms,
        )


class OllamaProvider:
    """Local Ollama /api/chat adapter with streaming, tool calling, and client-side history."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        keep_alive: str = "10m",
        stream_enabled: bool = True,
        max_history_messages: int = 20,
        request_timeout: float = 20.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._default_model = model
        self._keep_alive = keep_alive
        self._stream_enabled = stream_enabled
        self._max_history = max(4, max_history_messages)
        self._request_timeout = request_timeout
        self._messages: list[dict[str, Any]] = []
        self._availability_cache: tuple[float, bool] | None = None

    def reset(self) -> None:
        self._messages.clear()

    def is_available(self) -> bool:
        now = time.monotonic()
        if self._availability_cache is not None and now - self._availability_cache[0] < 10.0:
            return self._availability_cache[1]

        available = False
        try:
            resp = requests.get(f"{self._base_url}/api/tags", timeout=0.6)
            if resp.ok:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                target = self._default_model
                available = any(
                    m == target or m == f"{target}:latest" or m.split(":")[0] == target
                    for m in models
                )
        except Exception:
            available = False

        self._availability_cache = (now, available)
        return available

    def invalidate_availability_cache(self) -> None:
        self._availability_cache = None

    def _trim_history(self) -> None:
        if len(self._messages) <= self._max_history:
            return
        # Keep the most recent messages starting from a user turn so tool messages stay paired.
        trimmed = self._messages[-self._max_history :]
        for idx, msg in enumerate(trimmed):
            if msg.get("role") == "user":
                self._messages = trimmed[idx:]
                return
        self._messages = trimmed

    @staticmethod
    def _to_ollama_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]

    def send_user(
        self,
        text: str,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse:
        self._messages.append({"role": "user", "content": text})
        self._trim_history()
        return self._chat(
            tools=tools,
            system_instruction=system_instruction,
            model=model,
            on_text_delta=on_text_delta,
        )

    def send_tool_results(
        self,
        results: list[ToolResult],
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None = None,
        thinking_level: str | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> LLMResponse:
        for item in results:
            self._messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(item.result),
                }
            )
        return self._chat(
            tools=tools,
            system_instruction=system_instruction,
            model=model,
            on_text_delta=on_text_delta,
        )

    def _chat(
        self,
        *,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str | None,
        on_text_delta: TextDeltaFn | None,
    ) -> LLMResponse:
        started = time.monotonic()
        first_token_ms: int | None = None
        use_stream = self._stream_enabled and on_text_delta is not None

        payload: dict[str, Any] = {
            "model": model or self._default_model,
            "messages": [{"role": "system", "content": system_instruction}, *self._messages],
            "stream": use_stream,
            "keep_alive": self._keep_alive,
            "options": {"temperature": 0.3, "num_ctx": 2048},
        }
        if tools:
            payload["tools"] = self._to_ollama_tools(tools)

        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                stream=use_stream,
                timeout=self._request_timeout,
            )
            resp.raise_for_status()
        except Exception:
            self.invalidate_availability_cache()
            raise

        text_parts: list[str] = []
        raw_tool_calls: list[dict[str, Any]] = []

        if use_stream:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk_obj = json.loads(line)
                if chunk_obj.get("error"):
                    raise RuntimeError(str(chunk_obj["error"]))
                message = chunk_obj.get("message") or {}
                content = message.get("content") or ""
                if content:
                    if first_token_ms is None:
                        first_token_ms = round((time.monotonic() - started) * 1000)
                    text_parts.append(content)
                    on_text_delta(content)  # type: ignore[misc]
                if message.get("tool_calls"):
                    raw_tool_calls.extend(message["tool_calls"])
        else:
            data = resp.json()
            if data.get("error"):
                raise RuntimeError(str(data["error"]))
            message = data.get("message") or {}
            content = message.get("content") or ""
            if content:
                text_parts.append(content)
            if message.get("tool_calls"):
                raw_tool_calls.extend(message["tool_calls"])

        full_text = "".join(text_parts)
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or {}
            name = str(fn.get("name", ""))
            if not name:
                continue
            args = _parse_json_args(fn.get("arguments"))
            tool_calls.append(ToolCall(id=f"ollama_{idx}", name=name, arguments=args))

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": full_text}
        if raw_tool_calls:
            assistant_msg["tool_calls"] = raw_tool_calls
        self._messages.append(assistant_msg)

        return LLMResponse(
            text=full_text.strip(),
            tool_calls=tool_calls,
            interaction_id=None,
            ttft_ms=first_token_ms,
        )
