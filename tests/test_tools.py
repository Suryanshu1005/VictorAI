from __future__ import annotations

from pathlib import Path

from assistant.tools.notes import list_directory, make_list_notes, make_take_note
from assistant.tools.system import (
    get_system_status,
    list_installed_apps,
    open_app,
    open_folder,
    open_url,
    play_youtube,
    search_web,
)


def test_open_app_blocks_dangerous_shells_and_discovers_installed(monkeypatch) -> None:
    from assistant.tools import app_index, system as sys_mod

    for bad in ("powershell", "cmd", "Command Prompt", "regedit"):
        result = open_app(bad)
        assert result["ok"] is False, f"Expected block for {bad}"
        assert "blocked" in result["error"].lower()

    fake_apps = [
        app_index.InstalledApp(name="Discord", app_id="com.squirrel.Discord.Discord", norm_name="discord"),
        app_index.InstalledApp(name="Sticky Notes", app_id="Microsoft.MicrosoftStickyNotes!App", norm_name="sticky notes"),
        app_index.InstalledApp(name="Sticky Notes (new)", app_id="Microsoft.Office.OneNote.MemoryPreview", norm_name="sticky notes new"),
        app_index.InstalledApp(name="VLC media player", app_id="{GUID}\\VLC\\vlc.exe", norm_name="vlc media player"),
    ]
    launched: list[str] = []
    monkeypatch.setattr(sys_mod._APP_INDEX, "load", lambda refresh=False: fake_apps)
    monkeypatch.setattr(app_index.os, "startfile", lambda target: launched.append(target), raising=False)

    res = open_app("discrd")  # fuzzy match
    assert res["ok"] is True
    assert res["launched"] == "Discord"
    assert launched == [r"shell:AppsFolder\com.squirrel.Discord.Discord"]

    res_vlc = open_app("vlc")  # prefix match
    assert res_vlc["ok"] is True
    assert res_vlc["launched"] == "VLC media player"

    res_list = list_installed_apps("sticky")
    assert res_list["ok"] is True
    assert "Sticky Notes" in res_list["apps"]

    res_missing = open_app("totally_nonexistent_app_xyz")
    assert res_missing["ok"] is False


def test_app_index_filters_junk_and_blocked() -> None:
    from assistant.tools.app_index import is_blocked_app, is_junk_entry

    assert is_junk_entry("Uninstall Telegram", r"D:\Telegram\unins000.exe") is True
    assert is_junk_entry("Git FAQs", "https://github.com/git") is True
    assert is_junk_entry("WinRAR help", r"C:\WinRAR\WinRAR.chm") is True
    assert is_junk_entry("Discord", "com.squirrel.Discord.Discord") is False

    assert is_blocked_app("Windows PowerShell", r"{GUID}\powershell.exe") is True
    assert is_blocked_app("Command Prompt", r"{GUID}\cmd.exe") is True
    assert is_blocked_app("Discord", "com.squirrel.Discord.Discord") is False


def test_app_index_merges_startapps_and_shortcuts(monkeypatch) -> None:
    from assistant.tools import app_index

    start_apps = [
        app_index.InstalledApp(name="Discord", app_id="com.squirrel.Discord.Discord", norm_name="discord", source="start_apps"),
    ]
    shortcut_apps = [
        app_index.InstalledApp(name="Discord", app_id=r"C:\Users\Public\Desktop\Discord.lnk", norm_name="discord", source="desktop_lnk"),
        app_index.InstalledApp(name="Cyberpunk 2077", app_id=r"C:\Users\Public\Desktop\Cyberpunk 2077.lnk", norm_name="cyberpunk 2077", source="desktop_lnk"),
    ]
    monkeypatch.setattr(app_index, "_discover_via_startapps", lambda: start_apps)
    monkeypatch.setattr(app_index, "_discover_via_shortcuts", lambda: shortcut_apps)

    idx = app_index.AppIndex()
    match, _ = idx.find("Cyberpunk 2077")
    assert match is not None
    assert match.name == "Cyberpunk 2077"
    assert match.source == "desktop_lnk"

    # Prefer Get-StartApps entry when same app exists in both sources.
    discord, _ = idx.find("discord")
    assert discord is not None
    assert discord.source == "start_apps"

    # Drive paths like "C:\" must NEVER match random apps starting with "C".
    assert idx.find(r"C:\ ")[0] is None
    assert idx.find("C:\\")[0] is None
    assert idx.find("c")[0] is None


def test_open_folder_resolves_drives_and_paths(monkeypatch, tmp_path: Path) -> None:
    from assistant.tools import system as sys_mod

    launched: list[list[str]] = []

    class _DummyProc:
        def __init__(self, args, **kwargs) -> None:
            launched.append(list(args))

    monkeypatch.setattr(sys_mod.subprocess, "Popen", _DummyProc)

    res = open_folder(str(tmp_path))
    assert res["ok"] is True
    assert launched[-1][0] == "explorer.exe"
    assert launched[-1][1] == str(tmp_path)

    res_missing = open_folder(str(tmp_path / "does_not_exist"))
    assert res_missing["ok"] is False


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
