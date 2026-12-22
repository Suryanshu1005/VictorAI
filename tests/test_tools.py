from __future__ import annotations

from pathlib import Path

from assistant.tools.notes import list_directory, make_list_notes, make_take_note
from assistant.tools.system import get_system_status, open_app, open_url, play_youtube, search_web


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


def test_search_web_and_play_youtube(monkeypatch) -> None:
    from assistant.tools import system as sys_mod

    opened: list[str] = []
    monkeypatch.setattr(sys_mod.webbrowser, "open", lambda url: (opened.append(url), True)[1])

    assert search_web("   ")["ok"] is False

    res_domain = search_web("GitHub.com")
    assert res_domain["ok"] is True
    assert res_domain["url"] == "https://GitHub.com"
    assert res_domain["direct_domain"] is True

    res_google = search_web("python asyncio tutorial")
    assert res_google["ok"] is True
    assert res_google["url"] == "https://www.google.com/search?q=python+asyncio+tutorial"

    res_yt_search = search_web("interstellar theme", site="youtube")
    assert res_yt_search["ok"] is True
    assert res_yt_search["url"] == "https://www.youtube.com/results?search_query=interstellar+theme"

    # Mock YouTube video ID lookup -> plays direct watch URL with autoplay=1.
    monkeypatch.setattr(sys_mod, "_find_first_youtube_video_id", lambda q, timeout=6.0: "dQw4w9WgXcQ")
    res_play = play_youtube("never gonna give you up")
    assert res_play["ok"] is True
    assert res_play["mode"] == "video"
    assert res_play["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&autoplay=1"

    # Fallback to search results if lookup fails.
    def _boom(q: str, timeout: float = 6.0) -> str | None:
        raise TimeoutError("offline")

    monkeypatch.setattr(sys_mod, "_find_first_youtube_video_id", _boom)
    res_fb = play_youtube("lofi beats")
    assert res_fb["ok"] is True
    assert res_fb["mode"] == "search_results_fallback"
    assert "youtube.com/results?search_query=lofi+beats" in res_fb["url"]
    assert len(opened) == 5
