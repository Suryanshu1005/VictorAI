from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from assistant.registry import ConfirmFn, ToolRegistry

# Keywords that warrant the stronger model + deeper thinking level.
_DEEP_KEYWORDS = (
    "clean",
    "cleanup",
    "disk",
    "drive",
    "storage",
    "space",
    "cache",
    "large file",
    "big file",
    "heavy file",
    "analyze",
    "analyse",
    "drill",
    "recycle",
    "free up",
    "slow",
    "why is",
    "compare",
    "rank",
    "recommend",
    "audit",
    "plan",
    "process",
    "processes",
    "subprocess",
    "memory",
    "ram",
    "cpu",
    "kill",
    "task manager",
    "running",
    "my screen",
    "on screen",
    "look at this",
    "this error",
    "screenshot",
    "webpage",
    "web page",
    "read the page",
    "summarize the page",
    "click on",
    "fill the form",
    "browser tab",
)

_GREETING_RE = re.compile(
    r"^(hi|hey|hello|yo|sup|hola|good\s+(morning|afternoon|evening))(\s+(dude|bro|buddy|man|victor|jarvis|assistant|there))?[!?.]*$",
    re.IGNORECASE,
)
_ACK_RE = re.compile(
    r"^(ok|okay|k|got\s+it|alright|all\s+right|sure|cool|nice|great|awesome|sounds\s+good|fine|understood|perfect|good|nothing|no\s+thanks|nope|that'?s\s+all|never\s*mind|nevermind)(\s+(victor|jarvis|dude|bro|buddy|man))?[!?.]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^(thanks|thank\s+you|thx|ty)(\s+(so\s+much|a\s+lot|victor|jarvis|dude|bro|buddy|man))?[!?.]*$",
    re.IGNORECASE,
)
_SET_VOLUME_RE = re.compile(
    r"^(?:set\s+)?(?:the\s+)?(?:volume|sound|audio)\s+(?:to\s+)?(\d{1,3})\s*%?[.!?]*$",
    re.IGNORECASE,
)
_GET_VOLUME_RE = re.compile(
    r"^(?:what(?:'s| is)\s+(?:my\s+|the\s+)?)?(?:current\s+)?volume\??$",
    re.IGNORECASE,
)
_MUTE_RE = re.compile(r"^(?:mute|unmute|toggle\s+mute)(?:\s+(?:pc|audio|sound|volume|speakers?|my\s+pc))?[!.]*$", re.IGNORECASE)
_OPEN_APP_RE = re.compile(
    r"^(?:open|launch|start)\s+(notepad|calculator|calc|explorer|files|file\s+explorer|chrome|google\s+chrome|edge|microsoft\s+edge|vscode|vs\s+code|visual\s+studio\s+code|terminal|windows\s+terminal|settings|task\s+manager|taskmgr)[!.]*$",
    re.IGNORECASE,
)
_SYSTEM_STATUS_RE = re.compile(
    r"^(?:pc|system|battery|cpu|ram)\s+status\??$|^how(?:'s| is)\s+my\s+(?:pc|laptop|battery|system)(?:\s+doing)?\??$|^check\s+(?:my\s+)?(?:pc|system|battery|cpu|ram)(?:\s+status)?[.!?]*$",
    re.IGNORECASE,
)
_LOCK_PC_RE = re.compile(
    r"^lock\s+(?:my\s+|the\s+)?(?:pc|computer|laptop|screen|workstation)[!.]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FastPathOutcome:
    reply: str
    tool_calls: list[dict[str, Any]]


@dataclass(frozen=True)
class RouteChoice:
    tier: str  # "fast" or "deep"
    model: str
    thinking_level: str


def is_deep_query(user_text: str) -> bool:
    """Return True when a prompt needs the stronger cloud model and full storage tools."""
    lowered = user_text.strip().lower()
    return len(lowered) > 160 or any(keyword in lowered for keyword in _DEEP_KEYWORDS)


def choose_model_route(
    user_text: str,
    *,
    fast_model: str,
    deep_model: str,
    fast_thinking: str,
    deep_thinking: str,
) -> RouteChoice:
    """Pick fast Flash-Lite vs deeper model based on prompt complexity."""
    if is_deep_query(user_text):
        return RouteChoice(tier="deep", model=deep_model, thinking_level=deep_thinking)
    return RouteChoice(tier="fast", model=fast_model, thinking_level=fast_thinking)


def _format_system_status(res: dict[str, Any]) -> str:
    if not res.get("ok"):
        return f"Couldn't check system status: {res.get('error', 'unknown error')}."
    mem = res.get("memory", {})
    disk = res.get("disk", {})
    parts = [
        f"CPU {res.get('cpu_percent', '?')}%",
        f"RAM {mem.get('percent', '?')}% ({mem.get('used_gb', '?')}/{mem.get('total_gb', '?')} GB)",
        f"{disk.get('drive', 'C:\\')} {disk.get('free_gb', '?')} GB free of {disk.get('total_gb', '?')} GB",
    ]
    battery = res.get("battery")
    if isinstance(battery, dict):
        state = "charging" if battery.get("power_plugged") else "on battery"
        parts.append(f"Battery {battery.get('percent', '?')}% ({state})")
    return " | ".join(parts)


def try_local_fast_path(
    user_text: str,
    registry: ToolRegistry,
    *,
    assistant_name: str,
    confirm_fn: ConfirmFn | None = None,
    on_tool_event: Any = None,
) -> FastPathOutcome | None:
    """Handle unambiguous instant commands locally with zero LLM latency."""
    text = user_text.strip()
    if not text:
        return None

    if _GREETING_RE.match(text):
        reply = random.choice(
            [
                f"Hey! {assistant_name} here.",
                f"Hey! What's up?",
                f"Hi there! Ready when you are.",
            ]
        )
        return FastPathOutcome(reply=reply, tool_calls=[])

    if _THANKS_RE.match(text):
        return FastPathOutcome(
            reply=random.choice(["Anytime!", "You got it!", "Happy to help!"]),
            tool_calls=[],
        )

    if _ACK_RE.match(text):
        return FastPathOutcome(
            reply=random.choice(["Got it.", "All good.", "Sure thing."]),
            tool_calls=[],
        )

    def _run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
        res = registry.execute(name, args, confirm_fn=confirm_fn)
        if on_tool_event is not None:
            on_tool_event(name, args, res)
        return res

    match = _SET_VOLUME_RE.match(text)
    if match:
        level = max(0, min(100, int(match.group(1))))
        res = _run_tool("set_volume", {"level": level})
        reply = (
            f"Volume set to {res['volume_percent']}%."
            if res.get("ok")
            else f"Couldn't set volume: {res.get('error', 'unknown error')}."
        )
        return FastPathOutcome(reply=reply, tool_calls=[{"name": "set_volume", "args": {"level": level}, "result": res}])

    if _GET_VOLUME_RE.match(text):
        res = _run_tool("get_volume", {})
        if res.get("ok"):
            state = " (muted)" if res.get("muted") else ""
            reply = f"Volume is at {res['volume_percent']}%{state}."
        else:
            reply = f"Couldn't read volume: {res.get('error', 'unknown error')}."
        return FastPathOutcome(reply=reply, tool_calls=[{"name": "get_volume", "args": {}, "result": res}])

    match = _MUTE_RE.match(text)
    if match:
        want_word = text.lower().split()[0]
        trace: list[dict[str, Any]] = []
        if want_word in {"mute", "unmute"}:
            status = _run_tool("get_volume", {})
            trace.append({"name": "get_volume", "args": {}, "result": status})
            if status.get("ok"):
                already_muted = bool(status.get("muted"))
                if want_word == "mute" and already_muted:
                    return FastPathOutcome(reply="Already muted.", tool_calls=trace)
                if want_word == "unmute" and not already_muted:
                    return FastPathOutcome(reply="Already unmuted.", tool_calls=trace)
        res = _run_tool("toggle_mute", {})
        trace.append({"name": "toggle_mute", "args": {}, "result": res})
        if res.get("ok"):
            reply = "Muted." if res.get("muted") else f"Unmuted (volume {res.get('volume_percent', '?')}%)."
        else:
            reply = f"Couldn't toggle mute: {res.get('error', 'unknown error')}."
        return FastPathOutcome(reply=reply, tool_calls=trace)

    match = _OPEN_APP_RE.match(text)
    if match:
        app_name = match.group(1)
        res = _run_tool("open_app", {"app_name": app_name})
        reply = (
            f"Opened {res.get('launched', app_name)}."
            if res.get("ok")
            else f"Couldn't open {app_name}: {res.get('error', 'unknown error')}."
        )
        return FastPathOutcome(
            reply=reply,
            tool_calls=[{"name": "open_app", "args": {"app_name": app_name}, "result": res}],
        )

    if _SYSTEM_STATUS_RE.match(text):
        res = _run_tool("get_system_status", {})
        return FastPathOutcome(
            reply=_format_system_status(res),
            tool_calls=[{"name": "get_system_status", "args": {}, "result": res}],
        )

    if _LOCK_PC_RE.match(text):
        res = _run_tool("lock_workstation", {})
        if res.get("ok"):
            reply = "Workstation locked."
        elif res.get("cancelled"):
            reply = "Cancelled — PC stays unlocked."
        else:
            reply = f"Couldn't lock workstation: {res.get('error', 'unknown error')}."
        return FastPathOutcome(
            reply=reply,
            tool_calls=[{"name": "lock_workstation", "args": {}, "result": res}],
        )

    return None
