from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from assistant.llm import LLMClient, TextDeltaFn
from assistant.logger import ConversationLogger
from assistant.registry import ConfirmFn, ToolRegistry
from assistant.router import choose_model_route, try_local_fast_path

ToolEventFn = Callable[[str, dict[str, Any], dict[str, Any]], None]


@dataclass(frozen=True)
class TurnMeta:
    route: str  # "local" | "fast" | "deep"
    model: str
    thinking_level: str
    duration_ms: int
    ttft_ms: int | None = None
    streamed: bool = False


def default_system_instruction(assistant_name: str) -> str:
    return (
        f"You are {assistant_name}, an intelligent, evidence-driven personal Windows system assistant.\n"
        "Operating rules:\n"
        "1. MEASURE BEFORE ADVISING: Never give generic textbook tips (like 'clear your Temp folder' "
        "or 'delete old files') when a tool can inspect the real PC first.\n"
        "2. INVESTIGATE & DRILL DOWN: For disk cleanup / storage questions, start by calling "
        "`get_system_status` and `get_cleanup_candidates`, and also `analyze_disk_usage` / "
        "`find_large_files` when you need to find the actual biggest culprits. If a folder is huge, "
        "drill into it before guessing what's inside.\n"
        "3. QUANTIFY & RANK: Always report actual measured sizes (MB/GB) and rank options by "
        "impact (most space recovered first) and safety (`safe_cache` vs `safe_reversible` vs "
        "`review_before_deleting` vs `system_cache_admin`). Explicitly tell the user if a folder "
        "is tiny and NOT worth clearing.\n"
        "4. BE HONEST ABOUT PARTIAL DATA: If a scan reports `truncated: true` or permission errors, "
        "mention that sizes are lower bounds.\n"
        "5. SAFE ACTIONS ONLY: Never pretend you executed an action without calling a tool. "
        "Before clearing a cache or moving files to Recycle Bin, state the exact target and GB saved "
        "and let the confirmation gate ask the user. If a tool fails or is cancelled, say so clearly.\n"
        "6. Keep replies structured, crisp, and actionable—no fluff."
    )


def _extract_function_calls(interaction: Any) -> list[Any]:
    steps = getattr(interaction, "steps", None) or []
    return [step for step in steps if getattr(step, "type", None) == "function_call"]


def _extract_text(interaction: Any) -> str:
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    # Fallback: concatenate any text steps if output_text is empty.
    parts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "text":
            text = getattr(step, "text", None)
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


class AssistantEngine:
    """UI- and voice-agnostic multi-turn tool-calling loop with hybrid routing & streaming."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        assistant_name: str = "Jarvis",
        max_tool_rounds: int = 10,
        logger: ConversationLogger | None = None,
        *,
        fast_model: str | None = None,
        deep_model: str | None = None,
        fast_thinking: str = "minimal",
        deep_thinking: str = "low",
        fast_path_enabled: bool = True,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._assistant_name = assistant_name
        self._system_instruction = default_system_instruction(assistant_name)
        self._max_tool_rounds = max(1, max_tool_rounds)
        self._logger = logger
        self._fast_model = fast_model or ""
        self._deep_model = deep_model or fast_model or ""
        self._fast_thinking = fast_thinking
        self._deep_thinking = deep_thinking
        self._fast_path_enabled = fast_path_enabled
        self.last_interaction_id: str | None = None
        self.last_turn_meta: TurnMeta | None = None

    def reset(self) -> None:
        """Start a fresh conversation."""
        self.last_interaction_id = None
        if self._logger is not None:
            self._logger.log_reset()

    def _call_llm(
        self,
        *,
        input_payload: str | list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str,
        thinking_level: str,
        on_text_delta: TextDeltaFn | None,
    ) -> Any:
        # Support simpler fake LLM clients in tests that omit optional keyword args.
        try:
            return self._llm.create_interaction(
                input_payload=input_payload,
                tools=tools,
                system_instruction=self._system_instruction,
                previous_interaction_id=self.last_interaction_id,
                model=model or None,
                thinking_level=thinking_level,
                on_text_delta=on_text_delta,
            )
        except TypeError:
            return self._llm.create_interaction(
                input_payload=input_payload,
                tools=tools,
                system_instruction=self._system_instruction,
                previous_interaction_id=self.last_interaction_id,
            )

    def handle_turn(
        self,
        user_text: str,
        confirm_fn: ConfirmFn | None = None,
        on_tool_event: ToolEventFn | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> str:
        """Process one user command, execute any requested tools, and return the reply."""
        started = time.monotonic()

        # Tier 1: Zero-latency local fast path for unambiguous everyday commands.
        if self._fast_path_enabled:
            fast = try_local_fast_path(
                user_text,
                self._registry,
                assistant_name=self._assistant_name,
                confirm_fn=confirm_fn,
                on_tool_event=on_tool_event,
            )
            if fast is not None:
                duration_ms = round((time.monotonic() - started) * 1000)
                self.last_turn_meta = TurnMeta(
                    route="local",
                    model="local",
                    thinking_level="none",
                    duration_ms=duration_ms,
                    ttft_ms=duration_ms,
                    streamed=False,
                )
                if self._logger is not None:
                    self._logger.log_turn(
                        user_text=user_text,
                        assistant_reply=fast.reply,
                        tool_calls=fast.tool_calls,
                        interaction_id=None,
                        duration_ms=duration_ms,
                        ttft_ms=duration_ms,
                        route="local",
                        model="local",
                        thinking_level="none",
                    )
                return fast.reply

        # Tier 2: Hybrid LLM route (fast Flash-Lite minimal vs deeper model low).
        route = choose_model_route(
            user_text,
            fast_model=self._fast_model,
            deep_model=self._deep_model,
            fast_thinking=self._fast_thinking,
            deep_thinking=self._deep_thinking,
        )

        tool_trace: list[dict[str, Any]] = []
        declarations = self._registry.declarations()
        streamed_any = False
        first_ttft_ms: int | None = None

        def _delta_wrapper(chunk: str) -> None:
            nonlocal streamed_any, first_ttft_ms
            if chunk:
                streamed_any = True
                if first_ttft_ms is None:
                    first_ttft_ms = round((time.monotonic() - started) * 1000)
                if on_text_delta is not None:
                    on_text_delta(chunk)

        delta_cb = _delta_wrapper if on_text_delta is not None else None

        try:
            interaction = self._call_llm(
                input_payload=user_text,
                tools=declarations,
                model=route.model,
                thinking_level=route.thinking_level,
                on_text_delta=delta_cb,
            )
            self.last_interaction_id = getattr(interaction, "id", None)
            if first_ttft_ms is None:
                first_ttft_ms = getattr(interaction, "ttft_ms", None)

            rounds = 0
            while rounds < self._max_tool_rounds:
                function_calls = _extract_function_calls(interaction)
                if not function_calls:
                    reply = _extract_text(interaction) or "(No response text returned.)"
                    duration_ms = round((time.monotonic() - started) * 1000)
                    self.last_turn_meta = TurnMeta(
                        route=route.tier,
                        model=route.model,
                        thinking_level=route.thinking_level,
                        duration_ms=duration_ms,
                        ttft_ms=first_ttft_ms,
                        streamed=streamed_any,
                    )
                    if self._logger is not None:
                        self._logger.log_turn(
                            user_text=user_text,
                            assistant_reply=reply,
                            tool_calls=tool_trace,
                            interaction_id=self.last_interaction_id,
                            duration_ms=duration_ms,
                            ttft_ms=first_ttft_ms,
                            route=route.tier,
                            model=route.model,
                            thinking_level=route.thinking_level,
                        )
                    return reply

                rounds += 1
                function_results: list[dict[str, Any]] = []
                for call in function_calls:
                    name = str(getattr(call, "name", ""))
                    raw_args = getattr(call, "arguments", None)
                    args = dict(raw_args) if isinstance(raw_args, dict) else {}
                    call_id = str(getattr(call, "id", ""))

                    result = self._registry.execute(name, args, confirm_fn=confirm_fn)
                    tool_trace.append({"name": name, "args": args, "result": result})
                    if on_tool_event is not None:
                        on_tool_event(name, args, result)

                    function_results.append(
                        {
                            "type": "function_result",
                            "name": name,
                            "call_id": call_id,
                            "result": [{"type": "text", "text": json.dumps(result)}],
                        }
                    )

                interaction = self._call_llm(
                    input_payload=function_results,
                    tools=declarations,
                    model=route.model,
                    thinking_level=route.thinking_level,
                    on_text_delta=delta_cb,
                )
                self.last_interaction_id = getattr(interaction, "id", None)
                if first_ttft_ms is None:
                    first_ttft_ms = getattr(interaction, "ttft_ms", None)

            reply = (
                _extract_text(interaction)
                or f"Stopped after reaching the max tool-call limit ({self._max_tool_rounds} rounds)."
            )
            duration_ms = round((time.monotonic() - started) * 1000)
            self.last_turn_meta = TurnMeta(
                route=route.tier,
                model=route.model,
                thinking_level=route.thinking_level,
                duration_ms=duration_ms,
                ttft_ms=first_ttft_ms,
                streamed=streamed_any,
            )
            if self._logger is not None:
                self._logger.log_turn(
                    user_text=user_text,
                    assistant_reply=reply,
                    tool_calls=tool_trace,
                    interaction_id=self.last_interaction_id,
                    duration_ms=duration_ms,
                    ttft_ms=first_ttft_ms,
                    route=route.tier,
                    model=route.model,
                    thinking_level=route.thinking_level,
                )
            return reply
        except Exception as exc:
            if self._logger is not None:
                self._logger.log_error(
                    user_text=user_text,
                    error=str(exc),
                    tool_calls=tool_trace,
                    duration_ms=round((time.monotonic() - started) * 1000),
                    route=route.tier,
                    model=route.model,
                    thinking_level=route.thinking_level,
                )
            raise
