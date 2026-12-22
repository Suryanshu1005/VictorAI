from __future__ import annotations

import json
import sys
from typing import Any

from assistant.config import load_settings
from assistant.engine import AssistantEngine
from assistant.llm import GeminiProvider, OllamaProvider
from assistant.logger import ConversationLogger
from assistant.ollama_manager import OllamaServerManager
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
        '  - "Hi" / "Mute" / "Volume 40" / "Open notepad" (instant local rules)\n'
        '  - "Make it quieter" / "Save a note: buy milk" (local Ollama LLM — free!)\n'
        '  - "I need to clear my C drive" (deep Gemini route: disk & cache scan)\n'
        '  - "Lock my computer" (asks confirmation)\n'
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    settings = load_settings()

    if args and args[0].lower() == "doctor":
        from assistant.doctor import print_doctor_report, run_doctor

        return print_doctor_report(run_doctor(settings))

    has_gemini_key = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your_api_key_here"
    )

    if settings.llm_provider == "gemini" and not has_gemini_key:
        print(
            "Missing GEMINI_API_KEY (LLM_PROVIDER=gemini).\n"
            "1. Copy .env.example to .env\n"
            "2. Set GEMINI_API_KEY (or set LLM_PROVIDER=ollama to run 100% locally)\n"
            "3. Run `uv run assistant` again.",
            file=sys.stderr,
        )
        return 1

    logger = ConversationLogger(log_file=settings.log_file, model=settings.gemini_model)

    cloud_provider = (
        GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.fast_model,
            thinking_level=settings.thinking_level,
            stream_enabled=settings.stream_enabled,
        )
        if has_gemini_key and settings.llm_provider in {"hybrid", "gemini"}
        else None
    )
    registry = build_default_registry(
        settings,
        vision_fn=(cloud_provider.describe_image if cloud_provider is not None else None),
    )
    mcp_manager = None
    if settings.mcp_enabled:
        from assistant.mcp_client import MCPManager

        mcp_manager = MCPManager(settings.mcp_config_path)
        mcp_manager.connect_all(registry)
    ollama_manager: OllamaServerManager | None = None
    if settings.llm_provider in {"hybrid", "ollama"}:
        ollama_manager = OllamaServerManager(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            llm_library=settings.ollama_llm_library,
            keep_alive=settings.ollama_keep_alive,
            auto_start=settings.ollama_auto_start,
        )
        ollama_manager.ensure_running()

    local_provider = (
        OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            keep_alive=settings.ollama_keep_alive,
            stream_enabled=settings.stream_enabled,
        )
        if settings.llm_provider in {"hybrid", "ollama"}
        else None
    )

    ollama_ready = local_provider.is_available() if local_provider is not None else False
    if settings.llm_provider == "ollama" and not ollama_ready:
        print(
            f"Warning: Ollama model '{settings.ollama_model}' not reachable at "
            f"{settings.ollama_base_url}.\n"
            f"Start Ollama and run: ollama pull {settings.ollama_model}",
            file=sys.stderr,
        )
    elif settings.llm_provider == "hybrid" and not ollama_ready and cloud_provider is None:
        print(
            "No LLM backend ready: Ollama is offline/missing model and GEMINI_API_KEY is unset.\n"
            f"Start Ollama (`ollama pull {settings.ollama_model}`) or set GEMINI_API_KEY in .env.",
            file=sys.stderr,
        )
        return 1

    engine = AssistantEngine(
        registry=registry,
        cloud_provider=cloud_provider,
        local_provider=local_provider,
        provider_mode=settings.llm_provider,
        assistant_name=settings.assistant_name,
        persona=settings.assistant_persona,
        max_tool_rounds=settings.max_tool_rounds,
        logger=logger,
        fast_model=settings.fast_model,
        deep_model=settings.gemini_model,
        local_model=settings.ollama_model,
        fast_thinking=settings.thinking_level,
        deep_thinking=settings.deep_thinking_level,
        fast_path_enabled=settings.fast_path_enabled,
    )

    local_status = f"{settings.ollama_model} ({'ready' if ollama_ready else 'offline'})"
    cloud_status = (
        f"{settings.fast_model}/{settings.gemini_model}" if cloud_provider else "disabled"
    )
    print(
        f"{settings.assistant_name} ready [mode: {settings.llm_provider}]\n"
        f"  local-llm: {local_status} | cloud: {cloud_status}\n"
        f"  rules: {'on' if settings.fast_path_enabled else 'off'} | "
        f"stream: {'on' if settings.stream_enabled else 'off'} | "
        f"tools: {len(registry.list_tools())} | log: {settings.log_file}\n"
        "Type /help or /exit."
    )

    try:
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
                    if meta.route == "local_llm":
                        parts.append(meta.model)
                    elif meta.route != "local":
                        think = meta.thinking_level or "default"
                        parts.append(f"{meta.model}/{think}")
                    if meta.streamed and meta.ttft_ms is not None:
                        parts.append(f"ttft {meta.ttft_ms}ms")
                    parts.append(f"total {meta.duration_ms}ms")
                    note = f" ({meta.fallback_note})" if meta.fallback_note else ""
                    print(f"  [{' | '.join(parts)}]{note}")
            except Exception as exc:
                if header_printed:
                    print()
                print(f"  [error] Request failed: {exc}", file=sys.stderr)
    finally:
        if mcp_manager is not None:
            mcp_manager.close()
        if ollama_manager is not None:
            ollama_manager.stop()


if __name__ == "__main__":
    raise SystemExit(main())
