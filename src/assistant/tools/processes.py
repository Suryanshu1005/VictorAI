from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any

import psutil

from assistant.registry import ToolSpec

_PROTECTED_PROCESS_NAMES = frozenset(
    {
        "system",
        "system idle process",
        "registry",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "winlogon.exe",
        "services.exe",
        "lsass.exe",
        "svchost.exe",
        "dwm.exe",
        "explorer.exe",
        "spoolsv.exe",
        "fontdrvhost.exe",
    }
)


def _mb(num_bytes: int) -> float:
    return round(num_bytes / (1024**2), 2)


def _gb(num_bytes: int) -> float:
    return round(num_bytes / (1024**3), 2)


def _safe_cmdline(proc: psutil.Process, max_len: int = 160) -> str:
    try:
        raw = " ".join(proc.cmdline())
        return raw if len(raw) <= max_len else raw[: max_len - 3] + "..."
    except (psutil.Error, OSError):
        return ""


def list_top_processes(
    sort_by: str = "memory",
    top_n: int = 12,
    group_by_name: bool = True,
) -> dict[str, Any]:
    """List running Windows processes ranked by RAM or CPU usage (with real CPU sampling)."""
    key = sort_by.strip().lower()
    if key not in {"memory", "ram", "cpu"}:
        key = "memory"
    sort_metric = "cpu" if key == "cpu" else "memory"
    safe_top = max(1, min(30, int(top_n)))

    # Prime CPU counters first, wait briefly, then read real utilization.
    procs: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            proc.cpu_percent(None)
            procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    time.sleep(0.25)

    snapshots: list[dict[str, Any]] = []
    total_rss = 0
    for proc in procs:
        try:
            with proc.oneshot():
                pid = proc.pid
                if pid == 0:
                    continue
                name = proc.name() or f"pid-{pid}"
                rss = proc.memory_info().rss
                cpu = proc.cpu_percent(None)
                threads = proc.num_threads()
                status = proc.status()
            total_rss += rss
            snapshots.append(
                {
                    "pid": pid,
                    "name": name,
                    "memory_bytes": rss,
                    "memory_mb": _mb(rss),
                    "cpu_percent": round(cpu, 1),
                    "threads": threads,
                    "status": status,
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if group_by_name:
        grouped: dict[str, dict[str, Any]] = {}
        for item in snapshots:
            gkey = item["name"].lower()
            entry = grouped.get(gkey)
            if entry is None:
                grouped[gkey] = {
                    "name": item["name"],
                    "process_count": 1,
                    "memory_bytes": item["memory_bytes"],
                    "cpu_percent": item["cpu_percent"],
                    "threads": item["threads"],
                    "pids": [item["pid"]],
                }
            else:
                entry["process_count"] += 1
                entry["memory_bytes"] += item["memory_bytes"]
                entry["cpu_percent"] = round(entry["cpu_percent"] + item["cpu_percent"], 1)
                entry["threads"] += item["threads"]
                if len(entry["pids"]) < 8:
                    entry["pids"].append(item["pid"])

        rows = list(grouped.values())
        rows.sort(
            key=lambda r: r["cpu_percent"] if sort_metric == "cpu" else r["memory_bytes"],
            reverse=True,
        )
        top_rows = []
        for row in rows[:safe_top]:
            top_rows.append(
                {
                    "name": row["name"],
                    "process_count": row["process_count"],
                    "memory_mb": _mb(row["memory_bytes"]),
                    "memory_gb": _gb(row["memory_bytes"]),
                    "cpu_percent": row["cpu_percent"],
                    "threads": row["threads"],
                    "sample_pids": row["pids"],
                }
            )
    else:
        snapshots.sort(
            key=lambda r: r["cpu_percent"] if sort_metric == "cpu" else r["memory_bytes"],
            reverse=True,
        )
        top_rows = []
        for row in snapshots[:safe_top]:
            cleaned = dict(row)
            cleaned.pop("memory_bytes", None)
            top_rows.append(cleaned)

    return {
        "ok": True,
        "sort_by": sort_metric,
        "grouped_by_name": bool(group_by_name),
        "total_processes_scanned": len(snapshots),
        "total_rss_gb": _gb(total_rss),
        "processes": top_rows,
    }


def _describe_process(proc: psutil.Process) -> dict[str, Any]:
    with proc.oneshot():
        mem = proc.memory_info()
        try:
            exe = proc.exe()
        except (psutil.Error, OSError):
            exe = ""
        try:
            started = datetime.fromtimestamp(proc.create_time()).strftime("%Y-%m-%d %H:%M:%S")
        except (psutil.Error, OSError, ValueError):
            started = ""
        try:
            parent_pid = proc.ppid()
        except (psutil.Error, OSError):
            parent_pid = None

        children_info: list[dict[str, Any]] = []
        try:
            for child in proc.children(recursive=False)[:20]:
                try:
                    children_info.append(
                        {
                            "pid": child.pid,
                            "name": child.name(),
                            "memory_mb": _mb(child.memory_info().rss),
                            "status": child.status(),
                        }
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

        children_info.sort(key=lambda c: c["memory_mb"], reverse=True)

        return {
            "pid": proc.pid,
            "name": proc.name(),
            "status": proc.status(),
            "parent_pid": parent_pid,
            "memory_mb": _mb(mem.rss),
            "memory_gb": _gb(mem.rss),
            "cpu_percent": round(proc.cpu_percent(None), 1),
            "threads": proc.num_threads(),
            "started": started,
            "exe": exe,
            "cmdline": _safe_cmdline(proc),
            "child_count": len(children_info),
            "children": children_info,
        }


def get_process_details(target: str) -> dict[str, Any]:
    """Inspect a process by PID or name, including its direct subprocesses/children."""
    cleaned = str(target).strip()
    if not cleaned:
        return {"ok": False, "error": "Please provide a process name or PID."}

    matched: list[psutil.Process] = []
    if cleaned.isdigit():
        pid = int(cleaned)
        try:
            matched.append(psutil.Process(pid))
        except psutil.NoSuchProcess:
            return {"ok": False, "error": f"No running process found with PID {pid}."}
        except psutil.AccessDenied:
            return {"ok": False, "error": f"Access denied reading PID {pid}."}
    else:
        needle = cleaned.lower()
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if needle in name:
                    matched.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        if not matched:
            return {"ok": False, "error": f"No running process matching '{cleaned}'."}

    # Sample CPU briefly for matched processes.
    for proc in matched:
        try:
            proc.cpu_percent(None)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    time.sleep(0.2)

    details: list[dict[str, Any]] = []
    for proc in matched:
        try:
            details.append(_describe_process(proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if not details:
        return {"ok": False, "error": f"Matched '{cleaned}', but process details were inaccessible."}

    details.sort(key=lambda d: d["memory_mb"], reverse=True)
    total_mb = round(sum(d["memory_mb"] for d in details), 2)
    total_cpu = round(sum(d["cpu_percent"] for d in details), 1)

    return {
        "ok": True,
        "query": cleaned,
        "match_count": len(details),
        "total_memory_mb": total_mb,
        "total_memory_gb": round(total_mb / 1024, 2),
        "total_cpu_percent": total_cpu,
        "processes": details[:15],
        "truncated": len(details) > 15,
    }


def terminate_process(pid: int, force: bool = False) -> dict[str, Any]:
    """Terminate a specific user-approved process by PID (requires confirmation)."""
    target_pid = int(pid)
    if target_pid in (0, 4):
        return {"ok": False, "error": f"Refused: PID {target_pid} is a protected OS process."}
    if target_pid == os.getpid():
        return {"ok": False, "error": "Refused: cannot terminate the assistant's own process."}

    try:
        proc = psutil.Process(target_pid)
        name = proc.name()
    except psutil.NoSuchProcess:
        return {"ok": False, "error": f"No running process found with PID {target_pid}."}
    except psutil.AccessDenied:
        return {"ok": False, "error": f"Access denied inspecting PID {target_pid}."}

    if name.lower() in _PROTECTED_PROCESS_NAMES:
        return {"ok": False, "error": f"Refused: '{name}' is a protected Windows system process."}

    try:
        if force:
            proc.kill()
        else:
            proc.terminate()
        try:
            proc.wait(timeout=3.0)
            exited = True
        except psutil.TimeoutExpired:
            exited = False
    except psutil.AccessDenied:
        return {"ok": False, "error": f"Access denied terminating '{name}' (PID {target_pid})."}
    except psutil.NoSuchProcess:
        exited = True

    return {
        "ok": True,
        "pid": target_pid,
        "name": name,
        "forced": bool(force),
        "exited": exited,
    }


def get_process_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="list_top_processes",
            description=(
                "List running Windows processes ranked by RAM or CPU usage (real CPU % sample). "
                "Defaults to grouping multi-process apps (like Chrome/VS Code) by name."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "sort_by": {
                        "type": "string",
                        "enum": ["memory", "cpu"],
                        "description": "Metric to rank by: 'memory' (default) or 'cpu'.",
                    },
                    "top_n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "description": "Number of top entries to return (default 12).",
                    },
                    "group_by_name": {
                        "type": "boolean",
                        "description": "If true (default), combine subprocesses sharing the same executable name.",
                    },
                },
            },
            handler=list_top_processes,
            risk_level="safe",
        ),
        ToolSpec(
            name="get_process_details",
            description=(
                "Inspect detailed info for a specific process by PID or name (e.g. 'chrome', 'python', '1234'), "
                "including total RAM/CPU, executable path, command line, threads, and direct subprocesses/children."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Process PID (number) or executable name substring (e.g. 'chrome', 'code').",
                    }
                },
                "required": ["target"],
            },
            handler=get_process_details,
            risk_level="safe",
        ),
        ToolSpec(
            name="terminate_process",
            description=(
                "Terminate a specific running process by PID (blocks critical Windows system processes and self). "
                "Always requires user confirmation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pid": {
                        "type": "integer",
                        "description": "Exact PID of the process to terminate.",
                    },
                    "force": {
                        "type": "boolean",
                        "description": "If true, force-kill instead of graceful terminate (default false).",
                    },
                },
                "required": ["pid"],
            },
            handler=terminate_process,
            risk_level="confirm",
        ),
    ]
