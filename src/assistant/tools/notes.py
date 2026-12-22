from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from assistant.registry import ToolSpec

MAX_DIRECTORY_ENTRIES = 50


def make_take_note(notes_file: Path):
    def take_note(text: str) -> dict[str, Any]:
        """Append a timestamped note to the local markdown notes file."""
        cleaned = text.strip()
        if not cleaned:
            return {"ok": False, "error": "Note text cannot be empty."}

        notes_file.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{timestamp}] {cleaned}\n"
        with notes_file.open("a", encoding="utf-8") as handle:
            handle.write(entry)

        return {"ok": True, "saved": cleaned, "timestamp": timestamp, "file": str(notes_file)}

    return take_note


def make_list_notes(notes_file: Path):
    def list_notes(limit: int = 10) -> dict[str, Any]:
        """Read the most recent notes from the local markdown notes file."""
        safe_limit = max(1, min(100, int(limit)))
        if not notes_file.exists():
            return {"ok": True, "notes": [], "count": 0, "file": str(notes_file)}

        lines = [
            line.strip()
            for line in notes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        recent = lines[-safe_limit:]
        return {
            "ok": True,
            "notes": recent,
            "count": len(recent),
            "total": len(lines),
            "file": str(notes_file),
        }

    return list_notes


def list_directory(path: str = ".") -> dict[str, Any]:
    """List folders and files inside a directory (read-only, capped at 50 entries)."""
    target = Path(path).expanduser()
    if not target.exists():
        return {"ok": False, "error": f"Path does not exist: {target}"}
    if not target.is_dir():
        return {"ok": False, "error": f"Path is not a directory: {target}"}

    try:
        entries = sorted(
            target.iterdir(),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
    except PermissionError:
        return {"ok": False, "error": f"Permission denied reading: {target}"}

    items: list[dict[str, Any]] = []
    for entry in entries[:MAX_DIRECTORY_ENTRIES]:
        is_dir = entry.is_dir()
        item: dict[str, Any] = {
            "name": entry.name,
            "type": "dir" if is_dir else "file",
        }
        try:
            st = entry.stat()
            item["last_modified"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
            if not is_dir:
                item["size_bytes"] = st.st_size
                item["size_mb"] = round(st.st_size / (1024**2), 2)
        except OSError:
            pass
        items.append(item)
    return {
        "ok": True,
        "path": str(target.resolve()),
        "entries": items,
        "truncated": len(entries) > MAX_DIRECTORY_ENTRIES,
        "total_entries": len(entries),
    }


def get_notes_tools(notes_file: Path) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="take_note",
            description=(
                "Save a short timestamped note to the user's local notes file. "
                "ONLY call this when the user explicitly gives the note text; "
                "otherwise ask them what to write instead of inventing text."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Exact note text provided by the user. Never invent this.",
                    }
                },
                "required": ["text"],
            },
            handler=make_take_note(notes_file),
            risk_level="safe",
        ),
        ToolSpec(
            name="list_notes",
            description="Read the user's most recent saved notes.",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum number of recent notes to return (default 10).",
                    }
                },
            },
            handler=make_list_notes(notes_file),
            risk_level="safe",
        ),
        ToolSpec(
            name="list_directory",
            description="List files and folders inside a given directory path (read-only).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to inspect (defaults to current workspace).",
                    }
                },
            },
            handler=list_directory,
            risk_level="safe",
        ),
    ]
