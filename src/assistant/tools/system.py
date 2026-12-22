from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import webbrowser
from typing import Any
from urllib.parse import quote_plus, urlparse

import psutil

from assistant.registry import ToolSpec
from assistant.tools.app_index import AppIndex, is_blocked_app, launch_installed_app

_APP_INDEX = AppIndex()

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
    "paint": ("mspaint.exe",),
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
    """Launch a Windows application (priority aliases + auto-discovered Start Menu/Store apps)."""
    raw = app_name.strip()
    if not raw:
        return {"ok": False, "error": "App name cannot be empty."}
    if is_blocked_app(raw):
        return {
            "ok": False,
            "error": f"App '{raw}' is blocked for safety (shells and admin tools cannot be launched automatically).",
        }

    key = raw.lower().replace(" ", "_")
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

    if key in URI_ALLOWLIST:
        if sys.platform == "win32":
            os.startfile(URI_ALLOWLIST[key])  # type: ignore[attr-defined]
            return {"ok": True, "launched": key, "uri": URI_ALLOWLIST[key]}
        return {"ok": False, "error": f"'{key}' URI launch is only supported on Windows."}

    cmd = APP_ALLOWLIST.get(key)
    if cmd is not None:
        executable = shutil.which(cmd[0]) or _find_browser_fallback(key)
        if executable is not None:
            subprocess.Popen(
                [executable, *cmd[1:]],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return {"ok": True, "launched": key, "executable": executable}

    # Dynamic discovery across all installed Win32, Electron, Microsoft Store/UWP, and Steam apps.
    match, candidates = _APP_INDEX.find(raw)
    if match is None:
        match, candidates = _APP_INDEX.find(raw, refresh=True)
    if match is not None:
        return launch_installed_app(match)

    return {
        "ok": False,
        "error": f"Could not find an installed app matching '{raw}'.",
        "suggestions": [c.name for c in candidates[:5]],
    }


def open_folder(path: str) -> dict[str, Any]:
    """Open a local folder or drive (e.g. C:\\, D drive, Downloads) in Windows File Explorer."""
    raw = path.strip()
    if not raw:
        return {"ok": False, "error": "Folder or drive path cannot be empty."}

    lowered = raw.lower().rstrip(".!")
    home = os.path.expanduser("~")
    friendly_map: dict[str, str] = {
        "home": home,
        "user": home,
        "downloads": os.path.join(home, "Downloads"),
        "download": os.path.join(home, "Downloads"),
        "desktop": os.path.join(home, "Desktop"),
        "documents": os.path.join(home, "Documents"),
        "docs": os.path.join(home, "Documents"),
        "pictures": os.path.join(home, "Pictures"),
        "photos": os.path.join(home, "Pictures"),
        "music": os.path.join(home, "Music"),
        "videos": os.path.join(home, "Videos"),
    }
    drive_match = re.fullmatch(r"([a-z])(?:\s*drive|:\s*\\?/?)?", lowered)
    if drive_match:
        target = f"{drive_match.group(1).upper()}:\\"
    elif lowered in friendly_map:
        target = friendly_map[lowered]
    else:
        target = os.path.expandvars(os.path.expanduser(raw))

    if not os.path.isdir(target):
        return {"ok": False, "error": f"Folder or drive not found: '{target}'."}

    if sys.platform == "win32":
        subprocess.Popen(
            ["explorer.exe", os.path.normpath(target)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"ok": True, "opened": os.path.normpath(target)}
    return {"ok": False, "error": "open_folder is only supported on Windows."}


def list_installed_apps(query: str = "", limit: int = 500) -> dict[str, Any]:
    """Search installed Windows apps (auto-discovered from Start Menu, Desktop & Microsoft Store)."""
    all_apps = _APP_INDEX.load()
    clamped = max(1, min(500, int(limit)))
    matches = _APP_INDEX.search(query, limit=clamped)
    return {
        "ok": True,
        "query": query.strip(),
        "count": len(matches),
        "total": len(all_apps),
        "apps": [m.name for m in matches],
    }


_DOMAIN_RE = re.compile(
    r"^(?:https?://)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)(?:/\S*)?$",
    re.IGNORECASE,
)
_YT_VIDEO_RENDERER_RE = re.compile(
    r'"videoRenderer"\s*:\s*\{\s*"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"'
)
_YT_VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')


def open_url(url: str) -> dict[str, Any]:
    """Open an http or https URL in the default web browser."""
    cleaned = url.strip()
    if cleaned and "://" not in cleaned and _DOMAIN_RE.match(cleaned):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return {
            "ok": False,
            "error": "Only valid http:// or https:// URLs are allowed.",
        }

    opened = webbrowser.open(cleaned)
    return {"ok": bool(opened), "url": cleaned}


def search_web(query: str, site: str = "google") -> dict[str, Any]:
    """Open a website directly (for domains) or run a web/YouTube search in the browser."""
    cleaned = query.strip()
    if not cleaned:
        return {"ok": False, "error": "Search query cannot be empty."}

    site_key = site.strip().lower()
    if site_key == "youtube":
        url = f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"
        opened = webbrowser.open(url)
        return {"ok": bool(opened), "url": url, "query": cleaned, "site": "youtube"}

    # If the user asks to search for a bare domain like "github.com", open it directly.
    if " " not in cleaned and _DOMAIN_RE.match(cleaned):
        target = cleaned if cleaned.lower().startswith(("http://", "https://")) else f"https://{cleaned}"
        opened = webbrowser.open(target)
        return {"ok": bool(opened), "url": target, "direct_domain": True}

    url = f"https://www.google.com/search?q={quote_plus(cleaned)}"
    opened = webbrowser.open(url)
    return {"ok": bool(opened), "url": url, "query": cleaned, "site": "google"}


def _find_first_youtube_video_id(query: str, timeout: float = 6.0) -> str | None:
    search_url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
    req = urllib.request.Request(
        search_url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    match = _YT_VIDEO_RENDERER_RE.search(html) or _YT_VIDEO_ID_RE.search(html)
    return match.group(1) if match else None


def play_youtube(query: str) -> dict[str, Any]:
    """Find the top YouTube result for `query` and open/play it directly in the browser."""
    cleaned = query.strip()
    if not cleaned:
        return {"ok": False, "error": "Please say what video or song to play on YouTube."}

    # Already a YouTube URL.
    if cleaned.lower().startswith(("http://", "https://")) and "youtu" in cleaned.lower():
        opened = webbrowser.open(cleaned)
        return {"ok": bool(opened), "url": cleaned, "mode": "direct_url"}

    try:
        video_id = _find_first_youtube_video_id(cleaned)
    except Exception as exc:
        fallback_url = f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"
        opened = webbrowser.open(fallback_url)
        return {
            "ok": bool(opened),
            "url": fallback_url,
            "query": cleaned,
            "mode": "search_results_fallback",
            "note": f"Could not auto-select top video ({type(exc).__name__}); opened search results instead.",
        }

    if video_id:
        watch_url = f"https://www.youtube.com/watch?v={video_id}&autoplay=1"
        opened = webbrowser.open(watch_url)
        return {"ok": bool(opened), "url": watch_url, "video_id": video_id, "query": cleaned, "mode": "video"}

    fallback_url = f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"
    opened = webbrowser.open(fallback_url)
    return {
        "ok": bool(opened),
        "url": fallback_url,
        "query": cleaned,
        "mode": "search_results_fallback",
    }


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
            description=(
                "Open any installed Windows application by name (auto-discovers Win32, Electron, "
                "Microsoft Store/UWP, and Steam apps with fuzzy matching—e.g. Discord, Telegram, "
                "Spotify, Zoom, VLC, Word, Excel, Brave, VS Code, Chrome, Sticky Notes, Settings). "
                "Shells and admin tools (PowerShell, CMD, regedit) are blocked for safety."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name of the installed app to open.",
                    }
                },
                "required": ["app_name"],
            },
            handler=open_app,
            risk_level="safe",
        ),
        ToolSpec(
            name="open_folder",
            description=(
                "Open a local drive or folder directly in Windows File Explorer "
                "(e.g. 'C:', 'D drive', 'Downloads', 'Desktop', 'Documents', or a full folder path). "
                "Always use this instead of open_url or open_app for drives and folders."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Drive letter, friendly name (Downloads, Desktop, etc.), or folder path.",
                    }
                },
                "required": ["path"],
            },
            handler=open_folder,
            risk_level="safe",
        ),
        ToolSpec(
            name="list_installed_apps",
            description=(
                "Search or list all installed Windows apps (Start Menu, Desktop shortcuts, and Microsoft Store). "
                "When looking for a CATEGORY like 'games', 'browsers', 'code editors', or 'media players', "
                "leave `query` EMPTY so you receive the full list and can pick out every matching app yourself—"
                "do NOT pass query='game' because most games (e.g. Cyberpunk 2077, Counter-Strike 2) don't have 'game' in their name."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Specific app name substring only. Leave empty when categorizing (e.g. finding all games).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of app names to return (1-500, default 500).",
                    },
                },
            },
            handler=list_installed_apps,
            risk_level="safe",
        ),
        ToolSpec(
            name="open_url",
            description=(
                "Open a website URL (e.g. https://github.com or github.com) directly in the browser. "
                "Do NOT call open_app('chrome') first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "URL or domain to open (e.g. https://github.com).",
                    }
                },
                "required": ["url"],
            },
            handler=open_url,
            risk_level="safe",
        ),
        ToolSpec(
            name="search_web",
            description=(
                "Search Google or YouTube (or open a domain like github.com) directly in the browser. "
                "Call this instead of open_app('chrome') whenever the user says 'open Chrome and search for ...' "
                "or 'search ...'. Set site='youtube' for YouTube searches (use play_youtube to actually play a video)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query or domain (e.g. 'github.com', 'python tutorial').",
                    },
                    "site": {
                        "type": "string",
                        "enum": ["google", "youtube"],
                        "description": "Where to search ('google' by default, or 'youtube').",
                    },
                },
                "required": ["query"],
            },
            handler=search_web,
            risk_level="safe",
        ),
        ToolSpec(
            name="play_youtube",
            description=(
                "Find the top matching YouTube video and play it immediately in the browser. "
                "Use whenever the user asks to play a song, video, or search & play something on YouTube."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Song or video name to play on YouTube.",
                    }
                },
                "required": ["query"],
            },
            handler=play_youtube,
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
