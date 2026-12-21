from __future__ import annotations

from assistant.tools import desktop


def test_clipboard_round_trip(monkeypatch) -> None:
    store = {"text": ""}
    monkeypatch.setattr(desktop, "_write_clipboard_text", lambda txt: store.__setitem__("text", txt))
    monkeypatch.setattr(desktop, "_read_clipboard_text", lambda: (True, store["text"]))

    assert desktop.set_clipboard("Buy vegetables tomorrow")["ok"] is True
    got = desktop.get_clipboard()
    assert got["ok"] is True
    assert got["text"] == "Buy vegetables tomorrow"
    assert got["empty"] is False


def test_control_window_validation_and_missing(monkeypatch) -> None:
    bad_action = desktop.control_window("Chrome", "explode")
    assert bad_action["ok"] is False
    assert "allowed_actions" in bad_action

    empty_query = desktop.control_window("   ", "focus")
    assert empty_query["ok"] is False

    monkeypatch.setattr(
        desktop,
        "_enum_titled_windows",
        lambda: [{"hwnd": 101, "title": "Visual Studio Code", "pid": 42, "minimized": False, "active": True}],
    )
    missing = desktop.control_window("NonExistentApp", "minimize")
    assert missing["ok"] is False
    assert "Visual Studio Code" in missing["open_titles"]


def test_list_open_windows_shape(monkeypatch) -> None:
    monkeypatch.setattr(
        desktop,
        "_enum_titled_windows",
        lambda: [{"hwnd": 101, "title": "Notepad", "pid": 99, "minimized": False, "active": False}],
    )
    res = desktop.list_open_windows()
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["windows"][0]["title"] == "Notepad"


def test_media_control_aliases_and_validation(monkeypatch) -> None:
    pressed: list[int] = []
    monkeypatch.setattr(desktop, "_tap_key", lambda vk: pressed.append(vk))

    assert desktop.media_control("pause") == {"ok": True, "action": "play_pause"}
    assert desktop.media_control("skip") == {"ok": True, "action": "next"}
    assert desktop.media_control("prev") == {"ok": True, "action": "previous"}
    assert len(pressed) == 3

    bad = desktop.media_control("rewind_forever")
    assert bad["ok"] is False
    assert "allowed_actions" in bad


def test_create_sticky_note_rejects_empty() -> None:
    res = desktop.create_sticky_note("   ")
    assert res["ok"] is False
    assert "empty" in res["error"].lower()
