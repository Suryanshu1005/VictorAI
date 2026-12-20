from __future__ import annotations

import ctypes
import os
import sys
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from typing import Any

from assistant.registry import ToolSpec

_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

# Explicitly allowlisted safe cache targets for preview_cleanup / clean_cache.
def _build_cache_targets() -> dict[str, dict[str, Any]]:
    local = Path(os.environ.get("LOCALAPPDATA", "")) if os.environ.get("LOCALAPPDATA") else None
    roaming = Path(os.environ.get("APPDATA", "")) if os.environ.get("APPDATA") else None
    temp = Path(os.environ.get("TEMP", "")) if os.environ.get("TEMP") else None

    targets: dict[str, dict[str, Any]] = {}
    if temp:
        targets["user_temp"] = {
            "label": "User Temp (%TEMP%)",
            "paths": [temp],
            "safety": "safe_cache",
            "note": "Temporary app files; locked files in use are skipped safely.",
        }
    if local:
        targets["pip_cache"] = {
            "label": "pip Cache",
            "paths": [local / "pip" / "Cache"],
            "safety": "safe_cache",
            "note": "Downloaded Python wheels; safe to clear (re-downloaded if needed).",
        }
        targets["uv_cache"] = {
            "label": "uv Cache",
            "paths": [local / "uv" / "cache"],
            "safety": "safe_cache",
            "note": "Cached Python packages; safe to clear (re-downloaded if needed).",
        }
        targets["npm_cache"] = {
            "label": "npm Cache",
            "paths": [local / "npm-cache"],
            "safety": "safe_cache",
            "note": "Cached Node packages; safe to clear.",
        }
        targets["chrome_cache"] = {
            "label": "Chrome Browser Cache",
            "paths": [
                local / "Google" / "Chrome" / "User Data" / "Default" / "Cache",
                local / "Google" / "Chrome" / "User Data" / "Default" / "Code Cache",
            ],
            "safety": "safe_cache",
            "note": "Web cache only (does not delete history, bookmarks, or passwords).",
        }
        targets["edge_cache"] = {
            "label": "Edge Browser Cache",
            "paths": [
                local / "Microsoft" / "Edge" / "User Data" / "Default" / "Cache",
                local / "Microsoft" / "Edge" / "User Data" / "Default" / "Code Cache",
            ],
            "safety": "safe_cache",
            "note": "Web cache only (does not delete history, bookmarks, or passwords).",
        }
        targets["nvidia_cache"] = {
            "label": "NVIDIA Shader Cache",
            "paths": [local / "NVIDIA" / "DXCache"],
            "safety": "safe_cache",
            "note": "Compiled GPU shaders; rebuilt automatically as needed.",
        }
    if roaming:
        targets["vscode_cache"] = {
            "label": "VS Code Cache",
            "paths": [roaming / "Code" / "Cache", roaming / "Code" / "CachedData"],
            "safety": "safe_cache",
            "note": "VS Code cache files only (does not delete settings or extensions).",
        }
    return targets


def _is_reparse_or_symlink(entry: os.DirEntry[str]) -> bool:
    try:
        if entry.is_symlink():
            return True
        if sys.platform == "win32":
            stat_res = entry.stat(follow_symlinks=False)
            attrs = getattr(stat_res, "st_file_attributes", 0)
            if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
                return True
    except OSError:
        return True
    return False


def _scan_dir_size(path: Path, deadline: float) -> tuple[int, int, bool, int]:
    """Iteratively compute (total_bytes, file_count, truncated, skipped_errors)."""
    total_bytes = 0
    file_count = 0
    truncated = False
    skipped_errors = 0

    stack = [path]
    while stack:
        if time.monotonic() >= deadline:
            truncated = True
            break

        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if time.monotonic() >= deadline:
                        truncated = True
                        break
                    try:
                        if _is_reparse_or_symlink(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                    except OSError:
                        skipped_errors += 1
        except OSError:
            skipped_errors += 1

    return total_bytes, file_count, truncated, skipped_errors


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 2)


def _bytes_to_gb(num_bytes: int) -> float:
    return round(num_bytes / (1024**3), 2)


def _get_recycle_bin_info() -> dict[str, Any] | None:
    if sys.platform != "win32":
        return None

    class _SHQUERYRBINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("i64Size", ctypes.c_int64),
            ("i64NumItems", ctypes.c_int64),
        ]

    info = _SHQUERYRBINFO()
    info.cbSize = ctypes.sizeof(_SHQUERYRBINFO)
    hr = ctypes.windll.shell32.SHQueryRecycleBinW(None, ctypes.byref(info))
    if hr != 0:
        return None
    size_bytes = max(0, int(info.i64Size))
    return {
        "id": "recycle_bin",
        "label": "Recycle Bin",
        "exists": True,
        "size_mb": _bytes_to_mb(size_bytes),
        "size_gb": _bytes_to_gb(size_bytes),
        "file_count": max(0, int(info.i64NumItems)),
        "safety": "safe_reversible",
        "cleanable_by_tool": False,
        "note": "Already deleted items waiting for permanent removal. Empty via Windows Recycle Bin.",
    }


def _scan_downloads_summary(deadline: float) -> dict[str, Any] | None:
    downloads = Path.home() / "Downloads"
    if not _safe_exists(downloads) or not _safe_is_dir(downloads):
        return None

    now = time.time()
    thirty_days_sec = 30 * 86400
    total_bytes = 0
    file_count = 0
    old_bytes = 0
    old_count = 0
    largest: list[tuple[int, str, float]] = []
    truncated = False

    stack = [downloads]
    while stack:
        if time.monotonic() >= deadline:
            truncated = True
            break
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if time.monotonic() >= deadline:
                        truncated = True
                        break
                    try:
                        if _is_reparse_or_symlink(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            total_bytes += st.st_size
                            file_count += 1
                            age = now - st.st_mtime
                            if age >= thirty_days_sec:
                                old_bytes += st.st_size
                                old_count += 1
                            if st.st_size >= 25 * 1024 * 1024:
                                largest.append((st.st_size, entry.path, age / 86400))
                    except OSError:
                        continue
        except OSError:
            continue

    largest.sort(key=lambda item: item[0], reverse=True)
    return {
        "id": "downloads",
        "label": "Downloads Folder",
        "path": str(downloads),
        "exists": True,
        "size_mb": _bytes_to_mb(total_bytes),
        "size_gb": _bytes_to_gb(total_bytes),
        "file_count": file_count,
        "files_older_than_30_days": {
            "count": old_count,
            "size_mb": _bytes_to_mb(old_bytes),
            "size_gb": _bytes_to_gb(old_bytes),
        },
        "top_large_files": [
            {
                "path": p,
                "size_mb": _bytes_to_mb(sz),
                "age_days": round(age_d),
            }
            for sz, p, age_d in largest[:5]
        ],
        "truncated": truncated,
        "safety": "review_before_deleting",
        "cleanable_by_tool": False,
        "note": "May contain important installers/documents; inspect and move selected items to Recycle Bin.",
    }


def analyze_disk_usage(
    path: str = "C:\\",
    top_n: int = 12,
    timeout_seconds: int = 12,
) -> dict[str, Any]:
    """Measure real folder and file sizes directly inside `path`, ranked largest first."""
    target = Path(path).expanduser()
    try:
        if not target.exists():
            return {"ok": False, "error": f"Path does not exist: {target}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Path is not a directory: {target}"}
    except PermissionError:
        return {"ok": False, "error": f"Permission denied accessing: {target}"}

    safe_top = max(1, min(30, int(top_n)))
    total_budget = max(2, min(25, int(timeout_seconds)))
    global_deadline = time.monotonic() + total_budget

    try:
        entries = list(os.scandir(target))
    except PermissionError:
        return {"ok": False, "error": f"Permission denied reading: {target}"}

    results: list[dict[str, Any]] = []
    any_truncated = False

    # Give each subdirectory a fair share so one massive OS folder cannot starve the rest.
    dir_entries = [e for e in entries if e.is_dir(follow_symlinks=False) and not _is_reparse_or_symlink(e)]
    file_entries = [e for e in entries if e.is_file(follow_symlinks=False) and not _is_reparse_or_symlink(e)]

    # Measure direct files first (instant).
    for entry in file_entries:
        try:
            st = entry.stat(follow_symlinks=False)
            results.append(
                {
                    "name": entry.name,
                    "path": entry.path,
                    "type": "file",
                    "size_bytes": st.st_size,
                    "size_mb": _bytes_to_mb(st.st_size),
                    "size_gb": _bytes_to_gb(st.st_size),
                    "truncated": False,
                }
            )
        except OSError:
            continue

    remaining_dirs = len(dir_entries)
    for idx, entry in enumerate(dir_entries):
        remaining_time = global_deadline - time.monotonic()
        if remaining_time <= 0.1:
            any_truncated = True
            results.append(
                {
                    "name": entry.name,
                    "path": entry.path,
                    "type": "dir",
                    "size_bytes": 0,
                    "size_mb": 0.0,
                    "size_gb": 0.0,
                    "truncated": True,
                    "note": "Skipped due to scan time budget; call analyze_disk_usage directly on this folder.",
                }
            )
            continue

        left_count = max(1, remaining_dirs - idx)
        per_dir_budget = max(0.5, min(3.0, remaining_time / left_count * 1.5))
        dir_deadline = min(global_deadline, time.monotonic() + per_dir_budget)

        size_bytes, file_count, truncated, skipped_errors = _scan_dir_size(Path(entry.path), dir_deadline)
        if truncated:
            any_truncated = True

        item: dict[str, Any] = {
            "name": entry.name,
            "path": entry.path,
            "type": "dir",
            "size_bytes": size_bytes,
            "size_mb": _bytes_to_mb(size_bytes),
            "size_gb": _bytes_to_gb(size_bytes),
            "file_count": file_count,
            "truncated": truncated,
        }
        if skipped_errors:
            item["skipped_errors"] = skipped_errors
        results.append(item)

    results.sort(key=lambda r: r["size_bytes"], reverse=True)
    top_items = results[:safe_top]
    for item in top_items:
        item.pop("size_bytes", None)

    return {
        "ok": True,
        "path": str(target.resolve()),
        "entries_scanned": len(results),
        "any_truncated": any_truncated,
        "note": (
            "Some large folders hit the per-folder time cap; sizes shown for truncated items are lower bounds. "
            "Drill into large folders with analyze_disk_usage(path=...) for details."
            if any_truncated
            else "Scan completed within time budget."
        ),
        "largest_items": top_items,
    }


def find_large_files(
    path: str | None = None,
    min_mb: int = 100,
    top_n: int = 20,
    max_depth: int = 6,
    timeout_seconds: int = 12,
) -> dict[str, Any]:
    """Find the biggest individual files under `path` (defaults to user home folder)."""
    target = Path(path).expanduser() if path else Path.home()
    try:
        if not target.exists():
            return {"ok": False, "error": f"Path does not exist: {target}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Path is not a directory: {target}"}
    except PermissionError:
        return {"ok": False, "error": f"Permission denied accessing: {target}"}

    min_bytes = max(1, int(min_mb)) * 1024 * 1024
    safe_top = max(1, min(50, int(top_n)))
    safe_depth = max(1, min(12, int(max_depth)))
    deadline = time.monotonic() + max(2, min(25, int(timeout_seconds)))

    skip_names = {"$recycle.bin", "system volume information", "winsxs"}
    found: list[tuple[int, str, float]] = []
    skipped_errors = 0
    truncated = False
    now = time.time()

    stack: list[tuple[Path, int]] = [(target, 0)]
    while stack:
        if time.monotonic() >= deadline:
            truncated = True
            break
        current, depth = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if time.monotonic() >= deadline:
                        truncated = True
                        break
                    try:
                        if _is_reparse_or_symlink(entry):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if depth < safe_depth and entry.name.lower() not in skip_names:
                                stack.append((Path(entry.path), depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            if st.st_size >= min_bytes:
                                found.append((st.st_size, entry.path, st.st_mtime))
                    except OSError:
                        skipped_errors += 1
        except OSError:
            skipped_errors += 1

    found.sort(key=lambda item: item[0], reverse=True)
    files = [
        {
            "path": p,
            "size_mb": _bytes_to_mb(sz),
            "size_gb": _bytes_to_gb(sz),
            "last_modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d"),
            "age_days": max(0, round((now - mtime) / 86400)),
        }
        for sz, p, mtime in found[:safe_top]
    ]

    return {
        "ok": True,
        "path": str(target.resolve()),
        "min_mb": int(min_mb),
        "matches_found": len(found),
        "truncated": truncated,
        "skipped_errors": skipped_errors,
        "files": files,
    }


def get_cleanup_candidates(timeout_seconds: int = 10) -> dict[str, Any]:
    """Measure real recoverable space in common Windows caches, Temp, Recycle Bin, and Downloads."""
    deadline = time.monotonic() + max(3, min(20, int(timeout_seconds)))
    candidates: list[dict[str, Any]] = []

    # 1. Instant Recycle Bin query
    rb = _get_recycle_bin_info()
    if rb is not None:
        candidates.append(rb)

    # 2. Known safe cache directories
    cache_targets = _build_cache_targets()
    for target_id, meta in cache_targets.items():
        existing_paths = [p for p in meta["paths"] if _safe_exists(p)]
        if not existing_paths:
            continue

        total_bytes = 0
        total_files = 0
        truncated = False
        per_target_deadline = min(deadline, time.monotonic() + 2.0)
        for p in existing_paths:
            b, cnt, trunc, _ = _scan_dir_size(p, per_target_deadline)
            total_bytes += b
            total_files += cnt
            truncated = truncated or trunc

        candidates.append(
            {
                "id": target_id,
                "label": meta["label"],
                "paths": [str(p) for p in existing_paths],
                "exists": True,
                "size_mb": _bytes_to_mb(total_bytes),
                "size_gb": _bytes_to_gb(total_bytes),
                "file_count": total_files,
                "truncated": truncated,
                "safety": meta["safety"],
                "cleanable_by_tool": True,
                "note": meta["note"],
            }
        )

    # 3. Read-only system caches (informational, admin/Disk Cleanup recommended)
    sys_drive = os.environ.get("SystemDrive", "C:") + "\\"
    info_only = [
        (
            "windows_temp",
            "Windows Temp (C:\\Windows\\Temp)",
            Path(sys_drive) / "Windows" / "Temp",
            "Requires admin privileges or Windows Storage Sense.",
        ),
        (
            "windows_update_cache",
            "Windows Update Download Cache",
            Path(sys_drive) / "Windows" / "SoftwareDistribution" / "Download",
            "Clear via Windows Disk Cleanup / Storage Sense (not directly deleted).",
        ),
    ]
    for target_id, label, path, note in info_only:
        if not _safe_exists(path):
            continue
        per_target_deadline = min(deadline, time.monotonic() + 1.5)
        b, cnt, trunc, skipped = _scan_dir_size(path, per_target_deadline)
        candidates.append(
            {
                "id": target_id,
                "label": label,
                "paths": [str(path)],
                "exists": True,
                "size_mb": _bytes_to_mb(b),
                "size_gb": _bytes_to_gb(b),
                "file_count": cnt,
                "truncated": trunc,
                "skipped_errors": skipped,
                "safety": "system_cache_admin",
                "cleanable_by_tool": False,
                "note": note,
            }
        )

    # 4. Downloads summary (needs user review)
    downloads = _scan_downloads_summary(min(deadline, time.monotonic() + 2.5))
    if downloads is not None:
        candidates.append(downloads)

    candidates.sort(key=lambda c: c["size_mb"], reverse=True)

    safe_cache_mb = sum(c["size_mb"] for c in candidates if c["safety"] == "safe_cache")
    reversible_mb = sum(c["size_mb"] for c in candidates if c["safety"] == "safe_reversible")
    review_mb = sum(c["size_mb"] for c in candidates if c["safety"] == "review_before_deleting")

    return {
        "ok": True,
        "summary": {
            "safe_cache_total_gb": round(safe_cache_mb / 1024, 2),
            "safe_cache_total_mb": round(safe_cache_mb, 2),
            "recycle_bin_gb": round(reversible_mb / 1024, 2),
            "review_folders_gb": round(review_mb / 1024, 2),
        },
        "candidates": candidates,
    }


def _collect_target_files(paths: list[Path]) -> tuple[list[tuple[Path, int]], int]:
    files: list[tuple[Path, int]] = []
    skipped = 0
    for root in paths:
        if not _safe_exists(root):
            continue
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        try:
                            if _is_reparse_or_symlink(entry):
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                size = entry.stat(follow_symlinks=False).st_size
                                files.append((Path(entry.path), size))
                        except OSError:
                            skipped += 1
            except OSError:
                skipped += 1
    return files, skipped


def preview_cleanup(target: str) -> dict[str, Any]:
    """Dry-run preview of how much space clearing an allowlisted safe cache would free."""
    targets = _build_cache_targets()
    key = target.strip().lower()
    meta = targets.get(key)
    if meta is None:
        return {
            "ok": False,
            "error": f"Unknown or unsupported cache target: '{target}'.",
            "allowed_targets": sorted(targets.keys()),
        }

    existing = [p for p in meta["paths"] if _safe_exists(p)]
    if not existing:
        return {
            "ok": True,
            "target": key,
            "label": meta["label"],
            "file_count": 0,
            "size_mb": 0.0,
            "size_gb": 0.0,
            "sample_largest": [],
            "note": "Folder does not exist or is already empty.",
        }

    files, skipped = _collect_target_files(existing)
    total_bytes = sum(sz for _, sz in files)
    files.sort(key=lambda item: item[1], reverse=True)

    return {
        "ok": True,
        "target": key,
        "label": meta["label"],
        "paths": [str(p) for p in existing],
        "file_count": len(files),
        "skipped_unreadable": skipped,
        "size_mb": _bytes_to_mb(total_bytes),
        "size_gb": _bytes_to_gb(total_bytes),
        "sample_largest": [
            {"path": str(p), "size_mb": _bytes_to_mb(sz)} for p, sz in files[:5]
        ],
        "note": meta["note"],
    }


def clean_cache(target: str) -> dict[str, Any]:
    """Clear files inside an allowlisted safe cache target (requires confirmation)."""
    targets = _build_cache_targets()
    key = target.strip().lower()
    meta = targets.get(key)
    if meta is None:
        return {
            "ok": False,
            "error": f"Refused: '{target}' is not an allowlisted safe cache target.",
            "allowed_targets": sorted(targets.keys()),
        }

    existing = [p for p in meta["paths"] if _safe_exists(p)]
    if not existing:
        return {
            "ok": True,
            "target": key,
            "deleted_files": 0,
            "skipped_locked_files": 0,
            "freed_mb": 0.0,
            "freed_gb": 0.0,
        }

    files, _ = _collect_target_files(existing)
    deleted = 0
    skipped_locked = 0
    freed_bytes = 0

    for file_path, size in files:
        try:
            file_path.unlink()
            deleted += 1
            freed_bytes += size
        except OSError:
            skipped_locked += 1

    # Remove empty subdirectories left behind inside cache root(s), keeping the root itself.
    for root in existing:
        for dirpath, _, _ in os.walk(root, topdown=False):
            current = Path(dirpath)
            if current == root:
                continue
            try:
                current.rmdir()
            except OSError:
                pass

    return {
        "ok": True,
        "target": key,
        "label": meta["label"],
        "deleted_files": deleted,
        "skipped_locked_files": skipped_locked,
        "freed_mb": _bytes_to_mb(freed_bytes),
        "freed_gb": _bytes_to_gb(freed_bytes),
    }


def _is_protected_path(path: Path) -> bool:
    """Block catastrophic targets from Recycle Bin deletion."""
    resolved = path.resolve()
    home = Path.home().resolve()
    if resolved == home or resolved.parent == resolved:
        return True

    if sys.platform == "win32":
        sys_drive = Path(os.environ.get("SystemDrive", "C:") + "\\")
        protected = {
            (sys_drive / "Windows").resolve(),
            (sys_drive / "Program Files").resolve(),
            (sys_drive / "Program Files (x86)").resolve(),
            (sys_drive / "Users").resolve(),
            (sys_drive / "ProgramData").resolve(),
        }
        for p in protected:
            if resolved == p:
                return True
    return False


def _send_to_recycle_bin_windows(path: Path) -> tuple[bool, str]:
    FO_DELETE = 0x0003
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    # Must be double-null terminated.
    double_null_path = str(path.resolve()) + "\0\0"
    op = _SHFILEOPSTRUCTW()
    op.wFunc = FO_DELETE
    op.pFrom = double_null_path
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI

    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if result != 0 or op.fAnyOperationsAborted:
        return False, f"SHFileOperationW failed (code {result})"
    return True, "moved_to_recycle_bin"


def move_to_recycle_bin(paths: list[str]) -> dict[str, Any]:
    """Safely move specific user-approved files or folders to the Windows Recycle Bin."""
    if sys.platform != "win32":
        return {"ok": False, "error": "move_to_recycle_bin is only supported on Windows."}
    if not paths:
        return {"ok": False, "error": "No paths provided."}

    moved: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    total_bytes = 0

    for raw in paths:
        target = Path(raw).expanduser()
        if not _safe_exists(target):
            failed.append({"path": raw, "error": "Path does not exist or is inaccessible."})
            continue
        if _is_protected_path(target):
            failed.append({"path": raw, "error": "Refused: protected system or root folder."})
            continue

        if target.is_file():
            try:
                est_bytes = target.stat().st_size
            except OSError:
                est_bytes = 0
        else:
            est_bytes, _, _, _ = _scan_dir_size(target, time.monotonic() + 2.0)

        ok, msg = _send_to_recycle_bin_windows(target)
        if ok:
            total_bytes += est_bytes
            moved.append({"path": str(target.resolve()), "estimated_mb": _bytes_to_mb(est_bytes)})
        else:
            failed.append({"path": str(target.resolve()), "error": msg})

    return {
        "ok": len(failed) == 0,
        "moved": moved,
        "failed": failed,
        "estimated_freed_mb": _bytes_to_mb(total_bytes),
        "estimated_freed_gb": _bytes_to_gb(total_bytes),
    }


def get_storage_tools() -> list[ToolSpec]:
    cache_keys = sorted(_build_cache_targets().keys())
    return [
        ToolSpec(
            name="get_cleanup_candidates",
            description=(
                "Measure real disk space currently used by common Windows caches, Temp, "
                "Recycle Bin, Windows Update cache, and Downloads. Always call this FIRST "
                "when the user asks how to free disk space or clean up C drive."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "timeout_seconds": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 20,
                        "description": "Max scan time in seconds (default 10).",
                    }
                },
            },
            handler=get_cleanup_candidates,
            risk_level="safe",
        ),
        ToolSpec(
            name="analyze_disk_usage",
            description=(
                "Measure actual folder and file sizes directly inside a directory, ranked largest first. "
                "Use this to drill down into C:\\, Users, AppData\\Local, etc. to find real space hogs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path to analyze (e.g. 'C:\\\\' or 'C:\\\\Users\\\\Name\\\\AppData\\\\Local').",
                    },
                    "top_n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "description": "How many largest entries to return (default 12).",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 25,
                        "description": "Max scan time in seconds (default 12).",
                    },
                },
            },
            handler=analyze_disk_usage,
            risk_level="safe",
        ),
        ToolSpec(
            name="find_large_files",
            description=(
                "Find the biggest individual files inside a directory with exact sizes (MB/GB) "
                "and last-modified dates/age in days. Defaults to the user home folder if path is omitted."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to search recursively (defaults to user home directory).",
                    },
                    "min_mb": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Minimum file size in MB (default 100).",
                    },
                    "top_n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Maximum number of files to return (default 20).",
                    },
                    "max_depth": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 12,
                        "description": "Maximum folder recursion depth (default 6).",
                    },
                },
            },
            handler=find_large_files,
            risk_level="safe",
        ),
        ToolSpec(
            name="preview_cleanup",
            description=(
                f"Dry-run preview showing exact file count and MB/GB that clearing a safe cache would free "
                f"WITHOUT deleting anything. Allowed targets: {', '.join(cache_keys)}."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": f"Allowlisted cache target ({', '.join(cache_keys)}).",
                    }
                },
                "required": ["target"],
            },
            handler=preview_cleanup,
            risk_level="safe",
        ),
        ToolSpec(
            name="clean_cache",
            description=(
                f"Delete files inside an allowlisted safe cache target (skips locked files). "
                f"Always requires user confirmation. Only recommend if preview/measurement shows meaningful space. "
                f"Allowed targets: {', '.join(cache_keys)}."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": f"Allowlisted cache target ({', '.join(cache_keys)}).",
                    }
                },
                "required": ["target"],
            },
            handler=clean_cache,
            risk_level="confirm",
        ),
        ToolSpec(
            name="move_to_recycle_bin",
            description=(
                "Safely move specific user-approved files or folders to the Windows Recycle Bin (reversible). "
                "Always requires user confirmation and refuses root/system folders."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact file or folder paths to move to the Recycle Bin.",
                    }
                },
                "required": ["paths"],
            },
            handler=move_to_recycle_bin,
            risk_level="confirm",
        ),
    ]
