from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import webbrowser
from typing import Any
from urllib.parse import urlparse

import psutil

from assistant.registry import ToolSpec

# Explicitly allowlisted apps mapped to safe launch specs (no shell=True).
APP_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "explorer": ("explorer.exe",),
    "task_manager": ("taskmgr.exe",),
    "terminal": ("wt.exe",),
    "vscode": ("code",),
    "chrome": ("chrome",),
    "edge": ("msedge",),
}

# URI-based Windows shortcuts opened via os.startfile.
URI_ALLOWLIST: dict[str, str] = {
    "settings": "ms-settings:",
    "sticky_notes": "ms-stikynotes:",
}


def get_system_status() -> dict[str, Any]:
    """Read current CPU, memory, disk, and battery status."""
    cpu_percent = psutil.cpu_percent(interval=0.2)
    mem = psutil.virtual_memory()
    system_drive = os.environ.get("SystemDrive", "C:") + "\\" if sys.platform == "win32" else "/"
    disk = psutil.disk_usage(system_drive)

    battery_info: dict[str, Any] | None = None
    battery = psutil.sensors_battery()
    if battery is not None:
        secs_left = battery.secsleft
        minutes_left = (
            round(secs_left / 60)
            if secs_left not in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN)
            and secs_left >= 0
            else None
        )
        battery_info = {
            "percent": round(battery.percent, 1),
            "power_plugged": bool(battery.power_plugged),
            "minutes_left": minutes_left,
        }

    return {
        "ok": True,
        "cpu_percent": cpu_percent,
        "memory": {
            "percent": mem.percent,
            "used_gb": round(mem.used / (1024**3), 2),
            "total_gb": round(mem.total / (1024**3), 2),
        },
        "disk": {
            "drive": system_drive,
            "free_gb": round(disk.free / (1024**3), 2),
            "total_gb": round(disk.total / (1024**3), 2),
            "percent_used": disk.percent,
        },
        "battery": battery_info,
    }


def _find_browser_fallback(app_key: str) -> str | None:
    """Check common Windows install paths when browsers aren't on PATH."""
    if sys.platform != "win32":
        return None
    program_files = [
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
        os.environ.get("LocalAppData", ""),
    ]
    candidates: dict[str, list[str]] = {
        "chrome": [r"Google\Chrome\Application\chrome.exe"],
        "edge": [r"Microsoft\Edge\Application\msedge.exe"],
        "vscode": [r"Programs\Microsoft VS Code\Code.exe"],
    }
    for rel in candidates.get(app_key, []):
        for root in program_files:
            if not root:
                continue
            full = os.path.join(root, rel)
            if os.path.isfile(full):
                return full
    return None


def open_app(app_name: str) -> dict[str, Any]:
    """Launch an allowlisted Windows application."""
    key = app_name.strip().lower().replace(" ", "_")
    aliases = {
        "vs_code": "vscode",
        "visual_studio_code": "vscode",
        "calc": "calculator",
        "files": "explorer",
        "file_explorer": "explorer",
        "windows_terminal": "terminal",
        "google_chrome": "chrome",
        "microsoft_edge": "edge",
        "taskmgr": "task_manager",
        "sticky": "sticky_notes",
        "stickynotes": "sticky_notes",
    }
    key = aliases.get(key, key)

    allowed_names = sorted([*APP_ALLOWLIST.keys(), *URI_ALLOWLIST.keys()])

    if key in URI_ALLOWLIST:
        if sys.platform == "win32":
            os.startfile(URI_ALLOWLIST[key])  # type: ignore[attr-defined]
            return {"ok": True, "launched": key, "uri": URI_ALLOWLIST[key]}
        return {"ok": False, "error": f"'{key}' URI launch is only supported on Windows."}

    cmd = APP_ALLOWLIST.get(key)
    if cmd is None:
        return {
            "ok": False,
            "error": f"App '{app_name}' is not in the allowlist.",
            "allowed_apps": allowed_names,
        }

    executable = shutil.which(cmd[0]) or _find_browser_fallback(key)
    if executable is None:
        return {
            "ok": False,
            "error": f"Could not find executable for '{key}' ({cmd[0]}) on this PC.",
        }

    subprocess.Popen(
        [executable, *cmd[1:]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"ok": True, "launched": key, "executable": executable}


def open_url(url: str) -> dict[str, Any]:
    """Open an http or https URL in the default web browser."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return {
            "ok": False,
            "error": "Only valid http:// or https:// URLs are allowed.",
        }

    opened = webbrowser.open(cleaned)
    return {"ok": bool(opened), "url": cleaned}


def lock_workstation() -> dict[str, Any]:
    """Lock the Windows workstation screen (requires user confirmation)."""
    if sys.platform != "win32":
        return {"ok": False, "error": "lock_workstation is only supported on Windows."}

    result = ctypes.windll.user32.LockWorkStation()
    if result == 0:
        return {"ok": False, "error": "Windows LockWorkStation call failed."}
    return {"ok": True, "action": "workstation_locked"}


def get_system_tools() -> list[ToolSpec]:
    all_apps = sorted([*APP_ALLOWLIST.keys(), *URI_ALLOWLIST.keys()])
    return [
        ToolSpec(
            name="get_system_status",
            description="Check current PC CPU usage, RAM usage, free disk space, and battery level/charging status.",
            parameters={"type": "object", "properties": {}},
            handler=get_system_status,
            risk_level="safe",
        ),
        ToolSpec(
            name="open_app",
            description=f"Open an allowlisted Windows application. Allowed apps: {', '.join(all_apps)}.",
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": f"Name of the app to open ({', '.join(all_apps)}).",
                    }
                },
                "required": ["app_name"],
            },
            handler=open_app,
            risk_level="safe",
        ),
        ToolSpec(
            name="open_url",
            description="Open a web URL (http:// or https:// only) in the default browser.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full URL starting with https:// or http://.",
                    }
                },
                "required": ["url"],
            },
            handler=open_url,
            risk_level="safe",
        ),
        ToolSpec(
            name="lock_workstation",
            description="Lock the Windows screen immediately. Always requires user confirmation.",
            parameters={"type": "object", "properties": {}},
            handler=lock_workstation,
            risk_level="confirm",
        ),
    ]
