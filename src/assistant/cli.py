from __future__ import annotations

import json
import sys
from typing import Any

from assistant.config import load_settings
from assistant.engine import AssistantEngine
from assistant.llm import GeminiClient
from assistant.logger import ConversationLogger
from assistant.tools import build_default_registry


def _confirm_prompt(tool_name: str, args: dict[str, Any]) -> bool:
    formatted_args = json.dumps(args) if args else ""
    try:
        answer = input(f"  [confirm] Run {tool_name}({formatted_args})? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in {"y", "yes"}


def _print_tool_event(tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    status = "ok" if result.get("ok") else ("cancelled" if result.get("cancelled") else "error")
    formatted_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"  [tool] {tool_name}({formatted_args}) -> {status}")


def _print_help(assistant_name: str) -> None:
    print(
        f"\n{assistant_name} Commands:\n"
        "  /help         Show this help message\n"
        "  /tools        List registered system tools and risk levels\n"
        "  /history [n]  Show the last n logged entries (default 5)\n"
        "  /reset        Clear conversation memory\n"
        "  /exit         Quit\n"
        "\nExample prompts:\n"
        '  - "Hi" / "Mute" / "Volume 40" / "Open notepad" (instant local fast path)\n'
        '  - "I need to clear my C drive" (deep route: real disk & cache scan)\n'
        '  - "Save a note: buy coffee tomorrow"\n'
        '  - "What are my latest notes?"\n'
        '  - "Lock my computer" (asks confirmation)\n'
    )


def main() -> int:
    settings = load_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "your_api_key_here":
        print(
            "Missing GEMINI_API_KEY.\n"
            "1. Copy .env.example to .env\n"
            "2. Set GEMINI_API_KEY to your Google AI Studio API key\n"
            "3. Run `uv run assistant` again.",
            file=sys.stderr,
        )
        return 1

    registry = build_default_registry(settings)
    logger = ConversationLogger(log_file=settings.log_file, model=settings.gemini_model)
    llm = GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.fast_model,
        thinking_level=settings.thinking_level,
        stream_enabled=settings.stream_enabled,
    )
    engine = AssistantEngine(
        llm=llm,
        registry=registry,
        assistant_name=settings.assistant_name,
        max_tool_rounds=settings.max_tool_rounds,
        logger=logger,
        fast_model=settings.fast_model,
        deep_model=settings.gemini_model,
        fast_thinking=settings.thinking_level,
        deep_thinking=settings.deep_thinking_level,
        fast_path_enabled=settings.fast_path_enabled,
    )

    print(
        f"{settings.assistant_name} ready "
        f"(fast: {settings.fast_model}/{settings.thinking_level or 'default'}, "
        f"deep: {settings.gemini_model}/{settings.deep_thinking_level or 'default'}, "
        f"local-fast-path: {'on' if settings.fast_path_enabled else 'off'}, "
        f"stream: {'on' if settings.stream_enabled else 'off'}, "
        f"{len(registry.list_tools())} tools).\n"
        f"Logging to {settings.log_file}. Type /help or /exit."
    )

    while True:
        try:
            user_text = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not user_text:
            continue

        lowered = user_text.lower()
        if lowered in {"/exit", "/quit"}:
            print("Goodbye!")
            return 0
        if lowered == "/help":
            _print_help(settings.assistant_name)
            continue
        if lowered == "/tools":
            print("\nRegistered tools:")
            for spec in registry.list_tools():
                print(f"  - {spec.name} [{spec.risk_level}]: {spec.description}")
            continue
        if lowered == "/history" or lowered.startswith("/history "):
            parts = lowered.split(maxsplit=1)
            limit = 5
            if len(parts) == 2:
                try:
                    limit = max(1, int(parts[1]))
                except ValueError:
                    print("  [info] Usage: /history [number]")
                    continue
            entries = logger.recent(limit=limit)
            if not entries:
                print(f"  [info] No log entries yet in {settings.log_file}.")
                continue
            print(f"\nLast {len(entries)} logged entries ({settings.log_file}):")
            for item in entries:
                ts = item.get("timestamp", "?")
                event = item.get("event", "turn")
                route = item.get("route")
                dur = item.get("duration_ms")
                ttft = item.get("ttft_ms")
                meta_bits = []
                if route:
                    meta_bits.append(route)
                if ttft is not None:
                    meta_bits.append(f"ttft {ttft}ms")
                if dur is not None:
                    meta_bits.append(f"{dur}ms")
                meta_str = f" ({', '.join(meta_bits)})" if meta_bits else ""
                if event == "reset":
                    print(f"  [{ts}] --- session reset ---")
                elif event == "error":
                    print(f"  [{ts}] You: {item.get('user', '')}{meta_str}")
                    print(f"           ERROR: {item.get('error', '')}")
                else:
                    tools_used = ", ".join(tc.get("name", "") for tc in item.get("tool_calls", []))
                    suffix = f" [tools: {tools_used}]" if tools_used else ""
                    print(f"  [{ts}] You: {item.get('user', '')}{suffix}{meta_str}")
                    print(f"           {settings.assistant_name}: {item.get('assistant', '')}")
            continue
        if lowered == "/reset":
            engine.reset()
            print("  [info] Conversation memory cleared.")
            continue

        header_printed = False

        def _on_text_delta(chunk: str) -> None:
            nonlocal header_printed
            if not header_printed:
                print(f"{settings.assistant_name} > ", end="", flush=True)
                header_printed = True
            print(chunk, end="", flush=True)

        try:
            reply = engine.handle_turn(
                user_text,
                confirm_fn=_confirm_prompt,
                on_tool_event=_print_tool_event,
                on_text_delta=_on_text_delta if settings.stream_enabled else None,
            )
            if header_printed:
                print()
            else:
                print(f"{settings.assistant_name} > {reply}")

            meta = engine.last_turn_meta
            if meta is not None:
                parts = [meta.route]
                if meta.route != "local":
                    think = meta.thinking_level or "default"
                    parts.append(f"{meta.model}/{think}")
                if meta.streamed and meta.ttft_ms is not None:
                    parts.append(f"ttft {meta.ttft_ms}ms")
                parts.append(f"total {meta.duration_ms}ms")
                print(f"  [{' | '.join(parts)}]")
        except Exception as exc:
            if header_printed:
                print()
            print(f"  [error] Request failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
