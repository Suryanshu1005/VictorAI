from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from typing import Any

from assistant.registry import ToolSpec

_VK_CONTROL = 0x11
_VK_N = 0x4E
_VK_V = 0x56
_KEYEVENTF_KEYUP = 0x0002

_MEDIA_VK: dict[str, int] = {
    "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,  # VK_MEDIA_NEXT_TRACK
    "previous": 0xB1,  # VK_MEDIA_PREV_TRACK
    "stop": 0xB2,  # VK_MEDIA_STOP
}

_STICKY_NOTES_APP_ID = r"shell:AppsFolder\Microsoft.MicrosoftStickyNotes_8wekyb3d8bbwe!App"


def _press_combo(mod_vk: int, key_vk: int) -> None:
    user32 = ctypes.windll.user32
    user32.keybd_event(mod_vk, 0, 0, 0)
    time.sleep(0.03)
    user32.keybd_event(key_vk, 0, 0, 0)
    time.sleep(0.03)
    user32.keybd_event(key_vk, 0, _KEYEVENTF_KEYUP, 0)
    time.sleep(0.03)
    user32.keybd_event(mod_vk, 0, _KEYEVENTF_KEYUP, 0)


def _tap_key(vk: int) -> None:
    user32 = ctypes.windll.user32
    user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.03)
    user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)


def _read_clipboard_text() -> tuple[bool, str]:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
            data = win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
            return True, str(data) if data is not None else ""
        return True, ""
    finally:
        win32clipboard.CloseClipboard()


def _write_clipboard_text(text: str) -> None:
    import win32clipboard
    import win32con

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()


def get_clipboard() -> dict[str, Any]:
    """Read current text from the Windows clipboard."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Clipboard access is only supported on Windows."}
    try:
        _, text = _read_clipboard_text()
    except Exception as exc:
        return {"ok": False, "error": f"Failed to read clipboard: {exc}"}

    max_len = 4000
    truncated = len(text) > max_len
    return {
        "ok": True,
        "text": text[:max_len],
        "length": len(text),
        "empty": len(text) == 0,
        "truncated": truncated,
    }


def set_clipboard(text: str) -> dict[str, Any]:
    """Copy text to the Windows clipboard."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Clipboard access is only supported on Windows."}
    try:
        _write_clipboard_text(text)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to write clipboard: {exc}"}
    return {"ok": True, "copied_length": len(text)}


def _enum_titled_windows() -> list[dict[str, Any]]:
    import win32gui
    import win32process

    active_hwnd = win32gui.GetForegroundWindow()
    windows: list[dict[str, Any]] = []

    def _cb(hwnd: int, _extra: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return True
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            pid = None
        windows.append(
            {
                "hwnd": int(hwnd),
                "title": title,
                "pid": pid,
                "minimized": bool(win32gui.IsIconic(hwnd)),
                "active": hwnd == active_hwnd,
            }
        )
        return True

    win32gui.EnumWindows(_cb, None)
    return windows


def list_open_windows() -> dict[str, Any]:
    """List visible top-level Windows application windows."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Window listing is only supported on Windows."}
    try:
        windows = _enum_titled_windows()
    except Exception as exc:
        return {"ok": False, "error": f"Failed to enumerate windows: {exc}"}
    return {"ok": True, "count": len(windows), "windows": windows[:40]}


def _focus_hwnd(hwnd: int) -> bool:
    import win32con
    import win32gui

    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    # Windows restricts SetForegroundWindow unless an input key event occurred recently.
    for attempt in range(3):
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            user32 = ctypes.windll.user32
            user32.keybd_event(0x12, 0, 0, 0)  # Alt tap workaround
            user32.keybd_event(0x12, 0, _KEYEVENTF_KEYUP, 0)
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                pass
        time.sleep(0.12)
        if win32gui.GetForegroundWindow() == hwnd:
            return True
    return False


def control_window(title_query: str, action: str) -> dict[str, Any]:
    """Focus, minimize, maximize, restore, or gracefully close an open window matching `title_query`."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Window control is only supported on Windows."}

    act = action.strip().lower()
    allowed = {"focus", "minimize", "maximize", "restore", "close"}
    if act not in allowed:
        return {
            "ok": False,
            "error": f"Unsupported action '{action}'.",
            "allowed_actions": sorted(allowed),
        }

    query = title_query.strip().lower()
    if not query:
        return {"ok": False, "error": "title_query cannot be empty."}

    import win32con
    import win32gui

    windows = _enum_titled_windows()
    matches = [w for w in windows if query in w["title"].lower()]
    if not matches:
        return {
            "ok": False,
            "error": f"No open window title matches '{title_query}'.",
            "open_titles": [w["title"] for w in windows[:10]],
        }

    target = matches[0]
    hwnd = target["hwnd"]
    try:
        if act == "focus":
            if not _focus_hwnd(hwnd):
                return {
                    "ok": False,
                    "error": f"Windows blocked focusing '{target['title']}'.",
                }
        elif act == "minimize":
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
        elif act == "maximize":
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
        elif act == "restore":
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        elif act == "close":
            # WM_CLOSE behaves like clicking the X button (prompts to save unsaved work).
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except Exception as exc:
        return {"ok": False, "error": f"Failed to {act} '{target['title']}': {exc}"}

    return {"ok": True, "action": act, "window": target["title"], "hwnd": hwnd}


def create_sticky_note(text: str) -> dict[str, Any]:
    """Open Windows Sticky Notes, create a new note (Ctrl+N), and paste `text` into it."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Sticky Notes is only supported on Windows."}

    cleaned = text.strip()
    if not cleaned:
        return {"ok": False, "error": "Sticky note text cannot be empty."}

    # Save previous clipboard text so we can restore it afterward.
    previous_clip = ""
    try:
        _, previous_clip = _read_clipboard_text()
    except Exception:
        previous_clip = ""

    # Launch Sticky Notes (UWP AppsFolder path works reliably on Windows 10/11).
    try:
        subprocess.Popen(
            ["explorer.exe", _STICKY_NOTES_APP_ID],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        try:
            os.startfile("ms-stikynotes:")  # type: ignore[attr-defined]
        except Exception as exc:
            return {"ok": False, "error": f"Could not launch Sticky Notes: {exc}"}

    # Wait up to ~5s for a Sticky Notes window to appear.
    sticky_win: dict[str, Any] | None = None
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        matches = [
            w for w in _enum_titled_windows() if "sticky notes" in w["title"].lower()
        ]
        if matches:
            sticky_win = matches[0]
            break
        time.sleep(0.25)

    if sticky_win is None:
        return {
            "ok": False,
            "error": (
                "Sticky Notes did not appear in time. "
                "Make sure Microsoft Sticky Notes is installed."
            ),
        }

    try:
        if not _focus_hwnd(sticky_win["hwnd"]):
            return {
                "ok": False,
                "error": (
                    "Could not bring Sticky Notes to the foreground, so I didn't press Ctrl+N "
                    "to avoid typing into the wrong window."
                ),
            }
        time.sleep(0.35)
        _press_combo(_VK_CONTROL, _VK_N)
        time.sleep(0.45)
        _write_clipboard_text(cleaned)
        time.sleep(0.1)
        _press_combo(_VK_CONTROL, _VK_V)
        time.sleep(0.25)
    except Exception as exc:
        return {"ok": False, "error": f"Failed pasting into Sticky Notes: {exc}"}
    finally:
        if previous_clip:
            try:
                _write_clipboard_text(previous_clip)
            except Exception:
                pass

    return {"ok": True, "app": "Sticky Notes", "note": cleaned}


def media_control(action: str) -> dict[str, Any]:
    """Send global Windows media key (play_pause, next, previous, stop)."""
    if sys.platform != "win32":
        return {"ok": False, "error": "Media control is only supported on Windows."}

    act = action.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "play": "play_pause",
        "pause": "play_pause",
        "toggle": "play_pause",
        "skip": "next",
        "next_track": "next",
        "prev": "previous",
        "previous_track": "previous",
        "back": "previous",
    }
    act = aliases.get(act, act)
    vk = _MEDIA_VK.get(act)
    if vk is None:
        return {
            "ok": False,
            "error": f"Unsupported media action '{action}'.",
            "allowed_actions": sorted(_MEDIA_VK.keys()),
        }

    _tap_key(vk)
    return {"ok": True, "action": act}


def get_desktop_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="create_sticky_note",
            description=(
                "Create a real note inside the Windows Sticky Notes desktop app "
                "(opens Sticky Notes, presses Ctrl+N, and pastes the note text). "
                "ONLY call this when the user explicitly specifies what the note should say; "
                "if they haven't given the text yet, ASK them first instead of inventing placeholder text."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Exact note content provided by the user. Never invent or guess this.",
                    }
                },
                "required": ["text"],
            },
            handler=create_sticky_note,
            risk_level="safe",
        ),
        ToolSpec(
            name="get_clipboard",
            description="Read the current text copied to the Windows clipboard.",
            parameters={"type": "object", "properties": {}},
            handler=get_clipboard,
            risk_level="safe",
        ),
        ToolSpec(
            name="set_clipboard",
            description="Copy text to the Windows clipboard.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to copy to the clipboard.",
                    }
                },
                "required": ["text"],
            },
            handler=set_clipboard,
            risk_level="safe",
        ),
        ToolSpec(
            name="list_open_windows",
            description="List currently open visible Windows application windows (with title, PID, active/minimized).",
            parameters={"type": "object", "properties": {}},
            handler=list_open_windows,
            risk_level="safe",
        ),
        ToolSpec(
            name="control_window",
            description="Focus, minimize, maximize, restore, or gracefully close an open window matching a title substring.",
            parameters={
                "type": "object",
                "properties": {
                    "title_query": {
                        "type": "string",
                        "description": "Substring of the window title (e.g. 'Chrome', 'Visual Studio Code', 'Notepad').",
                    },
                    "action": {
                        "type": "string",
                        "enum": ["focus", "minimize", "maximize", "restore", "close"],
                        "description": "Window action to perform.",
                    },
                },
                "required": ["title_query", "action"],
            },
            handler=control_window,
            risk_level="safe",
        ),
        ToolSpec(
            name="media_control",
            description="Control active media playback using Windows media keys (play_pause, next, previous, stop).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["play_pause", "next", "previous", "stop"],
                        "description": "Media playback action.",
                    }
                },
                "required": ["action"],
            },
            handler=media_control,
            risk_level="safe",
        ),
    ]
