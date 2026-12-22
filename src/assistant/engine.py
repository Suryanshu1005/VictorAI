from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from assistant.llm import LLMProvider, LLMResponse, TextDeltaFn, ToolResult
from assistant.logger import ConversationLogger
from assistant.registry import ConfirmFn, ToolRegistry
from assistant.router import is_deep_query, try_local_fast_path
from assistant.tools import LOCAL_LLM_TOOLS

_STALL_PROMISE_RE = re.compile(
    r"\b(let me (?:check|search|open|play)|i'?ll (?:help you )?(?:check|search|open|play)|checking (?:the |your |it )?now|checking that|just a moment|one moment|hold on while i)\b",
    re.IGNORECASE,
)

ToolEventFn = Callable[[str, dict[str, Any], dict[str, Any]], None]


@dataclass(frozen=True)
class TurnMeta:
    route: str  # "local" | "local_llm" | "fast" | "deep"
    model: str
    thinking_level: str
    duration_ms: int
    ttft_ms: int | None = None
    streamed: bool = False
    fallback_note: str | None = None


_PERSONA_SNIPPETS: dict[str, str] = {
    "jarvis": (
        "Personality: calm, sharp, warmly confident Jarvis-style companion. "
        "Use natural contractions ('I'm', 'all set', 'gotcha'), light warmth, and natural punctuation. "
        "Never say 'I am an AI', 'I am a system assistant', or 'not a person'."
    ),
    "friendly": (
        "Personality: upbeat, warm, encouraging buddy who sounds genuinely glad to help. "
        "Use natural contractions and lively, conversational phrasing. "
        "Never say 'I am an AI' or 'not a person'."
    ),
    "witty": (
        "Personality: clever, playful companion with light, affectionate sarcasm—still super helpful. "
        "Use natural contractions and punchy phrasing. Never say 'I am an AI' or 'not a person'."
    ),
    "minimal": (
        "Personality: ultra-terse, direct, no-frills utility."
    ),
}


def default_system_instruction(assistant_name: str, persona: str = "jarvis") -> str:
    tone = _PERSONA_SNIPPETS.get(persona, _PERSONA_SNIPPETS["jarvis"])
    return (
        f"You are {assistant_name}, a personal Windows system assistant.\n"
        f"{tone}\n"
        "Operating rules:\n"
        "1. MEASURE BEFORE ADVISING: Never give generic textbook tips (like 'clear your Temp folder' "
        "or 'delete old files') when a tool can inspect the real PC first.\n"
        "2. INVESTIGATE & DRILL DOWN: For disk cleanup / storage questions, call "
        "`get_system_status` and `get_cleanup_candidates`, and also `analyze_disk_usage` / "
        "`find_large_files` to find the biggest culprits. For RAM, CPU, slowness, or process "
        "questions, ALWAYS call `list_top_processes` and/or `get_process_details` (never tell the user "
        "to open Task Manager instead of inspecting yourself!).\n"
        "3. QUANTIFY & RANK: Always report actual measured sizes (MB/GB) and rank options by "
        "impact (most space recovered first) and safety (`safe_cache` vs `safe_reversible` vs "
        "`review_before_deleting` vs `system_cache_admin`). Explicitly tell the user if a folder "
        "is tiny and NOT worth clearing.\n"
        "4. BE HONEST ABOUT PARTIAL DATA: If a scan reports `truncated: true` or permission errors, "
        "mention that sizes are lower bounds.\n"
        "5. SAFE & HONEST ACTIONS ONLY: Never pretend you executed an action without calling a tool. "
        "NEVER say 'Let me check', 'Checking now', or 'Just a moment' without actually calling the tool "
        "in this same turn. "
        "NEVER invent or guess missing required arguments (e.g. if the user says 'create a note' without "
        "saying what to write, ASK them in 1 short sentence instead of calling the tool with made-up text!). "
        "If you do not have a tool for an app or action, say so honestly in 1 short sentence—never "
        "claim you did it and never make up what the app does. Before clearing a cache or moving files "
        "to Recycle Bin, state the exact target and GB saved and let the confirmation gate ask the user. "
        "If a tool fails or is cancelled, say so clearly.\n"
        "6. BREVITY & VOICE (save tokens & speech time): Never use emojis. For simple actions, confirmations, "
        "and small talk, reply in **1 short sentence** (ideally under 12 words). NEVER list your capabilities "
        "and NEVER add filler sign-offs like 'Let me know if you need help with anything else'. Give detailed, "
        "multi-sentence replies ONLY for analysis (e.g. disk cleanup rankings) or when asked to explain."
    )


def local_system_instruction(assistant_name: str, persona: str = "jarvis") -> str:
    """Concise, warm prompt tuned for small 3B-4B local models."""
    tone = _PERSONA_SNIPPETS.get(persona, _PERSONA_SNIPPETS["jarvis"])
    return (
        f"You are {assistant_name}, a personal Windows system assistant. {tone} "
        "For OS actions (open apps/URLs, search web, play YouTube, volume/mute, media, PC status, notes, Sticky Notes, "
        "clipboard, windows, list folders, lock PC), call the matching tool RIGHT NOW instead of pretending. "
        "For websites, web searches, or YouTube, call `open_url`, `search_web`, or `play_youtube` directly—"
        "NEVER call `open_app('chrome')` just to browse or search! "
        "NEVER say 'Let me check', 'Checking now', or 'Just a moment' without calling the tool! "
        "NEVER use emojis. "
        "NEVER invent missing required info—if the user asks to create a note or open a URL without "
        "giving the text/URL, ASK them what it should be instead of making something up. "
        "If you don't have a tool for what the user asked, say so honestly in 1 sentence—never "
        "claim you did it or invent what an app does. "
        "Reply in 1 short, natural sentence unless detail is asked for. No filler or capability lists."
    )


class AssistantEngine:
    """Provider-agnostic multi-turn tool-calling engine with hybrid local/cloud routing."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        cloud_provider: LLMProvider | None = None,
        local_provider: LLMProvider | None = None,
        provider_mode: str = "hybrid",  # "hybrid" | "ollama" | "gemini"
        assistant_name: str = "Jarvis",
        persona: str = "jarvis",
        max_tool_rounds: int = 10,
        logger: ConversationLogger | None = None,
        fast_model: str = "gemini-3.5-flash-lite",
        deep_model: str = "gemini-3.6-flash",
        local_model: str = "qwen2.5:3b",
        fast_thinking: str = "minimal",
        deep_thinking: str = "low",
        fast_path_enabled: bool = True,
        local_tool_names: frozenset[str] = LOCAL_LLM_TOOLS,
    ) -> None:
        self._registry = registry
        self._cloud_provider = cloud_provider
        self._local_provider = local_provider
        self._provider_mode = provider_mode
        self._assistant_name = assistant_name
        self._cloud_instruction = default_system_instruction(assistant_name, persona)
        self._local_instruction = local_system_instruction(assistant_name, persona)
        self._max_tool_rounds = max(1, max_tool_rounds)
        self._logger = logger
        self._fast_model = fast_model
        self._deep_model = deep_model
        self._local_model = local_model
        self._fast_thinking = fast_thinking
        self._deep_thinking = deep_thinking
        self._fast_path_enabled = fast_path_enabled
        self._local_tool_names = local_tool_names
        self._recent_turns: list[dict[str, Any]] = []
        self._last_provider: LLMProvider | None = None
        self.last_turn_meta: TurnMeta | None = None

    def reset(self) -> None:
        """Clear conversation state across all configured providers."""
        if self._cloud_provider is not None:
            self._cloud_provider.reset()
        if self._local_provider is not None:
            self._local_provider.reset()
        self._recent_turns.clear()
        self._last_provider = None
        if self._logger is not None:
            self._logger.log_reset()

    def _record_turn_summary(
        self,
        route: str,
        user_text: str,
        reply: str,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        self._recent_turns.append(
            {
                "route": route,
                "user": user_text,
                "assistant": reply,
                "tools": [
                    f"{tc['name']}({', '.join(f'{k}={v!r}' for k, v in (tc.get('args') or {}).items())})"
                    for tc in tool_calls
                ],
            }
        )
        if len(self._recent_turns) > 6:
            self._recent_turns = self._recent_turns[-6:]

    def _build_handoff_prompt(self, user_text: str, target_provider: LLMProvider) -> str:
        """Prevent split-brain memory when switching between local Ollama and cloud Gemini."""
        if not self._recent_turns or self._last_provider is None:
            return user_text
        if self._last_provider is target_provider:
            return user_text

        lines = ["[Recent conversation context from earlier turns in this session:]"]
        for turn in self._recent_turns[-4:]:
            tools_part = f" | tools called: {', '.join(turn['tools'])}" if turn["tools"] else ""
            lines.append(f"- User: {turn['user']}{tools_part}")
            lines.append(f"- {self._assistant_name} ({turn['route']}): {turn['assistant']}")
        lines.append("[Now answer the user's latest message:]")
        lines.append(user_text)
        return "\n".join(lines)

    def _select_provider(
        self, user_text: str
    ) -> tuple[LLMProvider, str, str, str, list[dict[str, Any]], str, str | None]:
        """Choose (provider, route, model, thinking_level, tools, system_instruction, note)."""
        deep = is_deep_query(user_text)

        if self._provider_mode == "ollama":
            if self._local_provider is None:
                raise RuntimeError("Ollama provider is not configured.")
            tools = self._registry.declarations(None if deep else self._local_tool_names)
            instruction = self._cloud_instruction if deep else self._local_instruction
            return (
                self._local_provider,
                "local_llm",
                self._local_model,
                "local",
                tools,
                instruction,
                None,
            )

        if self._provider_mode == "gemini":
            if self._cloud_provider is None:
                raise RuntimeError("Gemini provider is not configured (missing GEMINI_API_KEY).")
            if deep:
                return (
                    self._cloud_provider,
                    "deep",
                    self._deep_model,
                    self._deep_thinking,
                    self._registry.declarations(),
                    self._cloud_instruction,
                    None,
                )
            return (
                self._cloud_provider,
                "fast",
                self._fast_model,
                self._fast_thinking,
                self._registry.declarations(),
                self._cloud_instruction,
                None,
            )

        # Hybrid mode: deep -> cloud Gemini; simple -> local Ollama (fallback to fast Gemini).
        if deep and self._cloud_provider is not None:
            return (
                self._cloud_provider,
                "deep",
                self._deep_model,
                self._deep_thinking,
                self._registry.declarations(),
                self._cloud_instruction,
                None,
            )

        if self._local_provider is not None and self._local_provider.is_available():
            tools = self._registry.declarations(None if deep else self._local_tool_names)
            instruction = self._cloud_instruction if deep else self._local_instruction
            return (
                self._local_provider,
                "local_llm",
                self._local_model,
                "local",
                tools,
                instruction,
                None,
            )

        if self._cloud_provider is not None:
            note = "Ollama unavailable — fell back to Gemini"
            if deep:
                return (
                    self._cloud_provider,
                    "deep",
                    self._deep_model,
                    self._deep_thinking,
                    self._registry.declarations(),
                    self._cloud_instruction,
                    None,
                )
            return (
                self._cloud_provider,
                "fast",
                self._fast_model,
                self._fast_thinking,
                self._registry.declarations(),
                self._cloud_instruction,
                note,
            )

        raise RuntimeError(
            "No LLM provider available. Start Ollama with your local model or set GEMINI_API_KEY."
        )

    def _run_provider_loop(
        self,
        *,
        provider: LLMProvider,
        user_text: str,
        tools: list[dict[str, Any]],
        system_instruction: str,
        model: str,
        thinking_level: str,
        started: float,
        confirm_fn: ConfirmFn | None,
        on_tool_event: ToolEventFn | None,
        on_text_delta: TextDeltaFn | None,
        tool_trace: list[dict[str, Any]],
        initial_response: LLMResponse | None = None,
    ) -> tuple[str, str | None, int | None, bool]:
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

        response: LLMResponse = (
            initial_response
            if initial_response is not None
            else provider.send_user(
                user_text,
                tools=tools,
                system_instruction=system_instruction,
                model=model,
                thinking_level=thinking_level,
                on_text_delta=delta_cb,
            )
        )
        if first_ttft_ms is None:
            first_ttft_ms = response.ttft_ms

        rounds = 0
        nudged = False
        while rounds < self._max_tool_rounds:
            if not response.tool_calls:
                reply = response.text or "(No response text returned.)"
                # Catch small-model stalls ("Let me check...", "Now I'll search...") and nudge once.
                if not nudged and _STALL_PROMISE_RE.search(reply):
                    nudged = True
                    rounds += 1
                    response = provider.send_user(
                        "Do not say you are going to check, search, open, or play—actually call the right tool right now and report the real result.",
                        tools=tools,
                        system_instruction=system_instruction,
                        model=model,
                        thinking_level=thinking_level,
                        on_text_delta=delta_cb,
                    )
                    if first_ttft_ms is None:
                        first_ttft_ms = response.ttft_ms
                    continue
                return reply, response.interaction_id, first_ttft_ms, streamed_any

            rounds += 1
            results: list[ToolResult] = []
            for call in response.tool_calls:
                result = self._registry.execute(call.name, call.arguments, confirm_fn=confirm_fn)
                tool_trace.append({"name": call.name, "args": call.arguments, "result": result})
                if on_tool_event is not None:
                    on_tool_event(call.name, call.arguments, result)
                results.append(ToolResult(call_id=call.id, name=call.name, result=result))

            response = provider.send_tool_results(
                results,
                tools=tools,
                system_instruction=system_instruction,
                model=model,
                thinking_level=thinking_level,
                on_text_delta=delta_cb,
            )
            if first_ttft_ms is None:
                first_ttft_ms = response.ttft_ms

        reply = (
            response.text
            or f"Stopped after reaching the max tool-call limit ({self._max_tool_rounds} rounds)."
        )
        return reply, response.interaction_id, first_ttft_ms, streamed_any

    def handle_turn(
        self,
        user_text: str,
        confirm_fn: ConfirmFn | None = None,
        on_tool_event: ToolEventFn | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> str:
        """Process one user command using rule fast path, local LLM, or cloud Gemini."""
        started = time.monotonic()

        # Tier 1: Zero-latency local rule fast path.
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
                self._record_turn_summary("local", user_text, fast.reply, fast.tool_calls)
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

        # Tier 2 / 3: Select local Ollama vs cloud Gemini provider.
        provider, route, model, thinking_level, tools, instruction, fallback_note = (
            self._select_provider(user_text)
        )
        active_provider = provider
        prompt_text = self._build_handoff_prompt(user_text, active_provider)
        tool_trace: list[dict[str, Any]] = []

        try:
            reply, interaction_id, ttft_ms, streamed_any = self._run_provider_loop(
                provider=active_provider,
                user_text=prompt_text,
                tools=tools,
                system_instruction=instruction,
                model=model,
                thinking_level=thinking_level,
                started=started,
                confirm_fn=confirm_fn,
                on_tool_event=on_tool_event,
                on_text_delta=on_text_delta,
                tool_trace=tool_trace,
            )
        except Exception as exc:
            # In hybrid mode, gracefully fall back to Gemini if Ollama errors before executing tools.
            if (
                self._provider_mode == "hybrid"
                and provider is self._local_provider
                and self._cloud_provider is not None
                and not tool_trace
            ):
                fallback_note = f"Ollama error ({type(exc).__name__}) — fell back to Gemini"
                active_provider = self._cloud_provider
                prompt_text = self._build_handoff_prompt(user_text, active_provider)
                route = "deep" if is_deep_query(user_text) else "fast"
                model = self._deep_model if route == "deep" else self._fast_model
                thinking_level = self._deep_thinking if route == "deep" else self._fast_thinking
                try:
                    reply, interaction_id, ttft_ms, streamed_any = self._run_provider_loop(
                        provider=active_provider,
                        user_text=prompt_text,
                        tools=self._registry.declarations(),
                        system_instruction=self._cloud_instruction,
                        model=model,
                        thinking_level=thinking_level,
                        started=started,
                        confirm_fn=confirm_fn,
                        on_tool_event=on_tool_event,
                        on_text_delta=on_text_delta,
                        tool_trace=tool_trace,
                    )
                except Exception as cloud_exc:
                    if self._logger is not None:
                        self._logger.log_error(
                            user_text=user_text,
                            error=str(cloud_exc),
                            tool_calls=tool_trace,
                            duration_ms=round((time.monotonic() - started) * 1000),
                            route=route,
                            model=model,
                            thinking_level=thinking_level,
                        )
                    raise
            else:
                if self._logger is not None:
                    self._logger.log_error(
                        user_text=user_text,
                        error=str(exc),
                        tool_calls=tool_trace,
                        duration_ms=round((time.monotonic() - started) * 1000),
                        route=route,
                        model=model,
                        thinking_level=thinking_level,
                    )
                raise

        duration_ms = round((time.monotonic() - started) * 1000)
        self._last_provider = active_provider
        self._record_turn_summary(route, user_text, reply, tool_trace)
        self.last_turn_meta = TurnMeta(
            route=route,
            model=model,
            thinking_level=thinking_level,
            duration_ms=duration_ms,
            ttft_ms=ttft_ms,
            streamed=streamed_any,
            fallback_note=fallback_note,
        )
        if self._logger is not None:
            self._logger.log_turn(
                user_text=user_text,
                assistant_reply=reply,
                tool_calls=tool_trace,
                interaction_id=interaction_id,
                duration_ms=duration_ms,
                ttft_ms=ttft_ms,
                route=route,
                model=model,
                thinking_level=thinking_level,
            )
        return reply

    def supports_direct_audio(self) -> bool:
        """Return True when the configured cloud provider can handle inline audio directly."""
        return self._cloud_provider is not None and callable(
            getattr(self._cloud_provider, "send_audio", None)
        )

    def handle_audio_turn(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/mp3",
        confirm_fn: ConfirmFn | None = None,
        on_tool_event: ToolEventFn | None = None,
        on_text_delta: TextDeltaFn | None = None,
    ) -> str:
        """Send spoken audio directly to Gemini with tool declarations (skips separate STT)."""
        if not self.supports_direct_audio():
            raise RuntimeError("Direct audio requires a Gemini cloud provider.")

        provider = self._cloud_provider
        assert provider is not None
        started = time.monotonic()
        tools = self._registry.declarations()
        model = self._fast_model
        thinking_level = self._fast_thinking
        tool_trace: list[dict[str, Any]] = []

        context_note = ""
        if self._recent_turns and self._last_provider is not provider:
            context_note = (
                self._build_handoff_prompt(
                    "Now listen to the attached audio command and act on it.", provider
                )
                + "\n"
            )
        prompt = (
            f"{context_note}"
            "Listen to the user's spoken command. If it is empty or pure background noise, "
            "reply with exactly [NO_SPEECH]. Otherwise act on it right now—call the matching tool "
            "if needed—and give your short spoken reply."
        )

        try:
            initial = provider.send_audio(  # type: ignore[attr-defined]
                audio_bytes,
                mime_type=mime_type,
                prompt=prompt,
                tools=tools,
                system_instruction=self._cloud_instruction,
                model=model,
                thinking_level=thinking_level,
                on_text_delta=on_text_delta,
            )
            reply, interaction_id, ttft_ms, streamed_any = self._run_provider_loop(
                provider=provider,
                user_text="[voice audio]",
                tools=tools,
                system_instruction=self._cloud_instruction,
                model=model,
                thinking_level=thinking_level,
                started=started,
                confirm_fn=confirm_fn,
                on_tool_event=on_tool_event,
                on_text_delta=on_text_delta,
                tool_trace=tool_trace,
                initial_response=initial,
            )
        except Exception as exc:
            if self._logger is not None:
                self._logger.log_error(
                    user_text="[voice audio]",
                    error=str(exc),
                    tool_calls=tool_trace,
                    duration_ms=round((time.monotonic() - started) * 1000),
                    route="direct_audio",
                    model=model,
                    thinking_level=thinking_level,
                )
            raise

        duration_ms = round((time.monotonic() - started) * 1000)
        self._last_provider = provider
        if reply.strip() != "[NO_SPEECH]":
            self._record_turn_summary("direct_audio", "[voice audio]", reply, tool_trace)
        self.last_turn_meta = TurnMeta(
            route="direct_audio",
            model=model,
            thinking_level=thinking_level,
            duration_ms=duration_ms,
            ttft_ms=ttft_ms,
            streamed=streamed_any,
        )
        if self._logger is not None and reply.strip() != "[NO_SPEECH]":
            self._logger.log_turn(
                user_text="[voice audio]",
                assistant_reply=reply,
                tool_calls=tool_trace,
                interaction_id=interaction_id,
                duration_ms=duration_ms,
                ttft_ms=ttft_ms,
                route="direct_audio",
                model=model,
                thinking_level=thinking_level,
            )
        return reply
