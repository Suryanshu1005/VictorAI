from __future__ import annotations

from pathlib import Path

from assistant.tools.notes import list_directory, make_list_notes, make_take_note
from assistant.tools.system import get_system_status, open_app, open_url


def test_open_app_rejects_non_allowlisted() -> None:
    result = open_app("powershell")
    assert result["ok"] is False
    assert "allowlist" in result["error"]
    assert "notepad" in result["allowed_apps"]


def test_open_url_rejects_unsafe_schemes() -> None:
    for bad in ("file:///C:/Windows/System32", "javascript:alert(1)", "not-a-url", "ftp://example.com"):
        result = open_url(bad)
        assert result["ok"] is False, f"Expected rejection for {bad}"


def test_notes_round_trip(tmp_path: Path) -> None:
    notes_file = tmp_path / "notes" / "notes.md"
    take_note = make_take_note(notes_file)
    list_notes = make_list_notes(notes_file)

    assert list_notes()["notes"] == []
    assert take_note("   ")["ok"] is False

    res1 = take_note("Buy coffee")
    res2 = take_note("Test Phase 1")
    assert res1["ok"] is True
    assert res2["ok"] is True

    listed = list_notes(limit=1)
    assert listed["ok"] is True
    assert listed["count"] == 1
    assert listed["total"] == 2
    assert "Test Phase 1" in listed["notes"][0]


def test_list_directory_and_missing_path(tmp_path: Path) -> None:
    (tmp_path / "alpha_dir").mkdir()
    (tmp_path / "beta.txt").write_text("hello", encoding="utf-8")

    result = list_directory(str(tmp_path))
    assert result["ok"] is True
    assert len(result["entries"]) == 2
    assert result["entries"][0]["name"] == "alpha_dir"
    assert result["entries"][0]["type"] == "dir"
    assert "last_modified" in result["entries"][0]
    assert result["entries"][1]["name"] == "beta.txt"
    assert result["entries"][1]["type"] == "file"
    assert result["entries"][1]["size_bytes"] == 5
    assert "size_mb" in result["entries"][1]

    missing = list_directory(str(tmp_path / "nope"))
    assert missing["ok"] is False


def test_get_system_status_shape() -> None:
    status = get_system_status()
    assert status["ok"] is True
    assert "cpu_percent" in status
    assert {"percent", "used_gb", "total_gb"}.issubset(status["memory"].keys())
    assert {"drive", "free_gb", "total_gb", "percent_used"}.issubset(status["disk"].keys())
    assert "battery" in status
