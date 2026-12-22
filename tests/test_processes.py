from __future__ import annotations

import os

from assistant.tools.processes import (
    get_process_details,
    list_top_processes,
    terminate_process,
)


def test_list_top_processes_grouped_and_ungrouped() -> None:
    grouped = list_top_processes(sort_by="memory", top_n=5, group_by_name=True)
    assert grouped["ok"] is True
    assert grouped["grouped_by_name"] is True
    assert len(grouped["processes"]) >= 1
    first = grouped["processes"][0]
    assert {"name", "process_count", "memory_mb", "cpu_percent", "sample_pids"}.issubset(
        first.keys()
    )

    ungrouped = list_top_processes(sort_by="cpu", top_n=5, group_by_name=False)
    assert ungrouped["ok"] is True
    assert ungrouped["grouped_by_name"] is False
    assert "pid" in ungrouped["processes"][0]


def test_get_process_details_for_self_and_missing() -> None:
    res = get_process_details(str(os.getpid()))
    assert res["ok"] is True
    assert res["match_count"] == 1
    proc = res["processes"][0]
    assert proc["pid"] == os.getpid()
    assert "memory_mb" in proc
    assert "children" in proc

    missing = get_process_details("99999999")
    assert missing["ok"] is False

    missing_name = get_process_details("__definitely_no_such_process_xyz__")
    assert missing_name["ok"] is False


def test_terminate_process_blocks_protected_and_self() -> None:
    assert terminate_process(0)["ok"] is False
    assert terminate_process(4)["ok"] is False
    assert terminate_process(os.getpid())["ok"] is False
