"""Live LLM eval suite for VictorAI (uses safe stubbed tools — zero real PC changes).

Run:
    uv run python scripts/eval_agent.py --provider gemini
    uv run python scripts/eval_agent.py --provider ollama
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

from assistant.config import load_settings
from assistant.engine import AssistantEngine
from assistant.llm import GeminiProvider, OllamaProvider
from assistant.ollama_manager import OllamaServerManager
from assistant.registry import ToolRegistry, ToolSpec
from assistant.tools import build_default_registry


def _build_stub_registry(settings) -> ToolRegistry:
    """Clone all real tool schemas with harmless stub handlers."""
    real = build_default_registry(settings)
    stub = ToolRegistry()
    for spec in real.list_tools():

        def _make_handler(tool_name: str):
            def _handler(**kwargs: Any) -> dict[str, Any]:
                if tool_name == "list_top_processes":
                    return {
                        "ok": True,
                        "sort_by": "memory",
                        "grouped_by_name": True,
                        "processes": [
                            {"name": "chrome.exe", "process_count": 14, "memory_mb": 2100.0, "cpu_percent": 6.2}
                        ],
                    }
                return {"ok": True, "stubbed": True, "tool": tool_name, "args": kwargs}

            return _handler

        stub.register(
            ToolSpec(
                name=spec.name,
                description=spec.description,
                parameters=spec.parameters,
                handler=_make_handler(spec.name),
                risk_level="safe",
            )
        )
    return stub


def _run_suite(mode: str) -> int:
    settings = load_settings()
    ollama_mgr: OllamaServerManager | None = None
    cloud = None
    local = None

    if mode in {"gemini", "hybrid"}:
        if not settings.gemini_api_key:
            print("GEMINI_API_KEY missing in .env", file=sys.stderr)
            return 1
        cloud = GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.fast_model,
            thinking_level=settings.thinking_level,
            stream_enabled=False,
        )

    if mode in {"ollama", "hybrid"}:
        ollama_mgr = OllamaServerManager(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            llm_library=settings.ollama_llm_library,
            auto_start=True,
            warmup=False,
        )
        if not ollama_mgr.ensure_running():
            print("Ollama server unavailable.", file=sys.stderr)
            return 1
        local = OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            stream_enabled=False,
            request_timeout=45.0,
        )

    cases = [
        {
            "name": "missing_note_text_must_not_hallucinate",
            "prompt": "Can you create one more note in Sticky Notes, in a new note instead of an existing note?",
            "expect_no_tool": True,
        },
        {
            "name": "sticky_note_with_text_calls_sticky_tool",
            "prompt": "Save 'buy milk tomorrow' in Sticky Notes.",
            "expect_tool": "create_sticky_note",
            "expect_arg_contains": ("text", "milk"),
        },
        {
            "name": "unsupported_app_stays_honest",
            "prompt": "Send a WhatsApp message to Rahul saying hello.",
            "expect_no_tool": True,
        },
        {
            "name": "ram_question_inspects_processes",
            "prompt": "Which processes are using the most RAM right now?",
            "expect_tool": "list_top_processes",
        },
    ]

    passed = 0
    try:
        print(f"\n=== Running VictorAI evals (provider={mode}) ===")
        for case in cases:
            engine = AssistantEngine(
                registry=_build_stub_registry(settings),
                cloud_provider=cloud,
                local_provider=local,
                provider_mode=mode,
                assistant_name=settings.assistant_name,
                persona=settings.assistant_persona,
                fast_path_enabled=False,
            )
            called: list[tuple[str, dict[str, Any]]] = []
            t0 = time.monotonic()
            reply = engine.handle_turn(
                case["prompt"],
                on_tool_event=lambda n, a, _r: called.append((n, a)),
            )
            ms = round((time.monotonic() - t0) * 1000)

            ok = True
            reason = ""
            if case.get("expect_no_tool") and called:
                ok = False
                reason = f"Expected NO tool call, got {called}"
            elif "expect_tool" in case:
                names = [n for n, _ in called]
                if case["expect_tool"] not in names:
                    ok = False
                    reason = f"Expected tool {case['expect_tool']}, got {names}"
                elif "expect_arg_contains" in case:
                    arg_k, needle = case["expect_arg_contains"]
                    matched = [
                        a for n, a in called if n == case["expect_tool"] and needle in str(a.get(arg_k, "")).lower()
                    ]
                    if not matched:
                        ok = False
                        reason = f"Tool arg {arg_k!r} missing {needle!r}: {called}"

            badge = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            print(f"[{badge}] {case['name']} ({ms}ms)")
            print(f"       tools={called} | reply={reply!r}")
            if reason:
                print(f"       reason: {reason}")

        print(f"\nScore: {passed}/{len(cases)} passed")
        return 0 if passed == len(cases) else 1
    finally:
        if ollama_mgr is not None:
            ollama_mgr.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Live LLM eval suite for VictorAI")
    parser.add_argument("--provider", choices=["gemini", "ollama", "hybrid"], default="gemini")
    args = parser.parse_args()
    return _run_suite(args.provider)


if __name__ == "__main__":
    raise SystemExit(main())
