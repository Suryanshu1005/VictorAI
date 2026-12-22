from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Dangerous shells, script hosts, and system-admin tools blocked from silent launching.
BLOCKED_NAME_TOKENS: tuple[str, ...] = (
    "powershell",
    "pwsh",
    "command prompt",
    "cmd.exe",
    "git bash",
    "git cmd",
    "registry editor",
    "regedit",
    "diskpart",
    "msconfig",
    "system configuration",
    "wscript",
    "cscript",
    "mshta",
    "disk cleanup",
    "defragment",
    "openssl command prompt",
    "sql shell",
)
BLOCKED_ID_SUFFIXES: tuple[str, ...] = (
    r"\cmd.exe",
    r"\powershell.exe",
    r"\powershell_ise.exe",
    r"\pwsh.exe",
    r"\regedit.exe",
    r"\diskpart.exe",
    r"\msconfig.exe",
    r"\wscript.exe",
    r"\cscript.exe",
    r"\mshta.exe",
    r"\cleanmgr.exe",
    r"\dfrgui.exe",
)
BLOCKED_EXACT_NAMES: frozenset[str] = frozenset({"cmd", "bash", "sh", "zsh", "wsl"})

_JUNK_PREFIXES: tuple[str, ...] = (
    "uninstall",
    "remove ",
    "what is new",
    "release notes",
    "visit our website",
)
_JUNK_NAME_KEYWORDS: tuple[str, ...] = (
    " faq",
    "faqs",
    "manual",
    "documentation",
    "user help",
    "website",
    "support center",
    "uninstall",
)
_JUNK_ID_EXTENSIONS: tuple[str, ...] = (
    ".txt",
    ".pdf",
    ".chm",
    ".url",
    ".bat",
    ".cmd",
    ".htm",
    ".html",
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_app_name(name: str) -> str:
    return _NON_ALNUM_RE.sub(" ", name.lower()).strip()


def is_blocked_app(name: str, app_id: str = "") -> bool:
    """Block shells and sensitive admin binaries from silent launching."""
    norm_name = normalize_app_name(name)
    if norm_name in BLOCKED_EXACT_NAMES:
        return True
    lower_name = name.strip().lower()
    if any(token in lower_name for token in BLOCKED_NAME_TOKENS):
        return True
    lower_id = app_id.strip().lower()
    if lower_id and any(lower_id.endswith(suffix) for suffix in BLOCKED_ID_SUFFIXES):
        return True
    return False


def is_junk_entry(name: str, app_id: str) -> bool:
    """Filter out uninstallers, docs, URL shortcuts, and batch wrappers from discovery."""
    lower_name = name.strip().lower()
    lower_id = app_id.strip().lower()
    if not lower_name or not lower_id:
        return True
    if lower_id.startswith(("http://", "https://")):
        return True
    if "unins" in Path(lower_id).name:
        return True
    if lower_name.startswith(_JUNK_PREFIXES):
        return True
    if any(kw in lower_name for kw in _JUNK_NAME_KEYWORDS):
        return True
    if any(lower_id.endswith(ext) for ext in _JUNK_ID_EXTENSIONS):
        return True
    return False


@dataclass(frozen=True)
class InstalledApp:
    name: str
    app_id: str
    norm_name: str
    source: str = "start_apps"


def _discover_via_startapps(timeout: float = 6.0) -> list[InstalledApp]:
    """Enumerate Win32 + Microsoft Store/UWP apps via read-only `Get-StartApps`."""
    if sys.platform != "win32":
        return []
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=creationflags,
            check=False,
        )
    except Exception:
        return []

    raw = (proc.stdout or "").strip()
    if proc.returncode != 0 or not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])

    found: list[InstalledApp] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        app_id = str(item.get("AppID") or "").strip()
        if is_junk_entry(name, app_id) or is_blocked_app(name, app_id):
            continue
        found.append(
            InstalledApp(
                name=name,
                app_id=app_id,
                norm_name=normalize_app_name(name),
                source="start_apps",
            )
        )
    return found


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except (OSError, PermissionError):
        return False


def _discover_via_shortcuts() -> list[InstalledApp]:
    """Scan Start Menu and Desktop `.lnk` shortcuts (pure Python, catches games/custom installs)."""
    if sys.platform != "win32":
        return []
    user_profile = Path(os.environ.get("USERPROFILE", ""))
    public_dir = Path(os.environ.get("PUBLIC", ""))
    recursive_roots = [
        Path(os.environ.get("ProgramData", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("AppData", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    shallow_roots = [
        public_dir / "Desktop",
        user_profile / "Desktop",
        user_profile / "OneDrive" / "Desktop",
    ]

    found: list[InstalledApp] = []
    for root, recursive in (
        *((r, True) for r in recursive_roots),
        *((r, False) for r in shallow_roots),
    ):
        if not str(root) or not _safe_is_dir(root):
            continue
        try:
            iterator = root.rglob("*.lnk") if recursive else root.glob("*.lnk")
            for lnk in iterator:
                name = lnk.stem.strip()
                app_id = str(lnk)
                if is_junk_entry(name, app_id) or is_blocked_app(name, app_id):
                    continue
                found.append(
                    InstalledApp(
                        name=name,
                        app_id=app_id,
                        norm_name=normalize_app_name(name),
                        source="desktop_lnk" if not recursive else "start_menu_lnk",
                    )
                )
        except (OSError, PermissionError):
            continue
    return found


def _dedupe_apps(apps: list[InstalledApp]) -> list[InstalledApp]:
    seen_pairs: set[tuple[str, str]] = set()
    seen_names: set[str] = set()
    unique: list[InstalledApp] = []
    for app in apps:
        pair = (app.norm_name, app.app_id.lower())
        if not app.norm_name or pair in seen_pairs:
            continue
        # Prefer first source (Get-StartApps) when an identical normalized name also has a .lnk.
        if app.source != "start_apps" and app.norm_name in seen_names:
            continue
        seen_pairs.add(pair)
        seen_names.add(app.norm_name)
        unique.append(app)
    unique.sort(key=lambda a: (len(a.norm_name), a.name.lower()))
    return unique


class AppIndex:
    """Cached, fuzzy-searchable index of installed Windows applications."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self._ttl_seconds = ttl_seconds
        self._apps: list[InstalledApp] = []
        self._loaded_at: float = 0.0

    def load(self, *, refresh: bool = False) -> list[InstalledApp]:
        now = time.monotonic()
        if not refresh and self._apps and (now - self._loaded_at) < self._ttl_seconds:
            return self._apps
        # Merge all sources: Get-StartApps covers Store/UWP + registered Win32 apps,
        # while Start Menu / Desktop shortcuts catch games & custom launchers (e.g. Cyberpunk 2077).
        discovered = _discover_via_startapps() + _discover_via_shortcuts()
        self._apps = _dedupe_apps(discovered)
        self._loaded_at = now
        return self._apps

    def find(self, query: str, *, refresh: bool = False) -> tuple[InstalledApp | None, list[InstalledApp]]:
        raw = query.strip()
        # Reject filesystem paths / drive specs (e.g. "C:\") so they never prefix-match random apps.
        if "\\" in raw or ":/" in raw or (len(raw) >= 2 and raw[1] == ":"):
            return None, []
        norm_q = normalize_app_name(raw)
        if not norm_q:
            return None, []

        apps = self.load(refresh=refresh)
        # 1. Exact normalized match (prefer shorter / non-"(new)" canonical entries).
        exact = [a for a in apps if a.norm_name == norm_q]
        if exact:
            exact.sort(key=lambda a: ("(" in a.name, len(a.name)))
            return exact[0], exact[:5]

        # Skip fuzzy/prefix matching on 1-char queries like "c".
        if len(norm_q) < 2:
            return None, []

        # 2. Prefix / word-boundary substring match.
        starts = [a for a in apps if a.norm_name.startswith(norm_q)]
        if starts:
            starts.sort(key=lambda a: (len(a.norm_name), "(" in a.name))
            return starts[0], starts[:5]

        contains = [a for a in apps if f" {norm_q} " in f" {a.norm_name} "]
        if contains:
            contains.sort(key=lambda a: (len(a.norm_name), "(" in a.name))
            return contains[0], contains[:5]

        # 3. Fuzzy match (handles minor speech/typo differences).
        by_norm: dict[str, InstalledApp] = {}
        for app in apps:
            by_norm.setdefault(app.norm_name, app)
        close_norms = difflib.get_close_matches(norm_q, list(by_norm.keys()), n=5, cutoff=0.62)
        if close_norms:
            matches = [by_norm[n] for n in close_norms]
            return matches[0], matches

        return None, []

    def search(self, query: str = "", *, limit: int = 250) -> list[InstalledApp]:
        apps = self.load()
        norm_q = normalize_app_name(query)
        if not norm_q:
            return apps[:limit]
        scored: list[InstalledApp] = []
        for app in apps:
            if norm_q in app.norm_name:
                scored.append(app)
        if not scored:
            _, fuzzy = self.find(query)
            scored = fuzzy
        return scored[:limit]


def launch_installed_app(app: InstalledApp) -> dict[str, Any]:
    """Launch a discovered app safely without shell=True."""
    if is_blocked_app(app.name, app.app_id):
        return {
            "ok": False,
            "error": f"App '{app.name}' is blocked for safety.",
        }
    if sys.platform != "win32":
        return {"ok": False, "error": "Dynamic app launching is only supported on Windows."}

    target = (
        app.app_id
        if app.app_id.lower().endswith(".lnk") and os.path.isfile(app.app_id)
        else f"shell:AppsFolder\\{app.app_id}"
    )
    os.startfile(target)  # type: ignore[attr-defined]
    return {"ok": True, "launched": app.name, "app_id": app.app_id, "source": app.source}
