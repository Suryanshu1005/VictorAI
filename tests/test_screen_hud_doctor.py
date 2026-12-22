from __future__ import annotations

from pathlib import Path

import numpy as np

from assistant.config import Settings
from assistant.doctor import print_doctor_report, run_doctor
from assistant.tools.screen import _encode_rgb_to_jpeg, make_analyze_screen, take_screenshot
from assistant.voice.hud import StatusHUD


def test_encode_rgb_to_jpeg_resizes_and_outputs_jpeg() -> None:
    rgb = np.zeros((720, 1600, 3), dtype=np.uint8)
    rgb[:, :800, 0] = 255  # left half red
    rgb[:, 800:, 2] = 255  # right half blue

    jpeg_bytes, out_w, out_h = _encode_rgb_to_jpeg(rgb, max_width=640, quality=75)
    assert jpeg_bytes[:2] == b"\xff\xd8"  # JPEG SOI marker
    assert out_w == 640
    assert out_h == 288
    assert len(jpeg_bytes) > 500


def test_analyze_screen_and_take_screenshot(monkeypatch, tmp_path: Path) -> None:
    from assistant.tools import screen as screen_mod

    fake_jpeg = b"\xff\xd8\xff\xe0fake-jpeg"
    monkeypatch.setattr(
        screen_mod,
        "capture_screen_jpeg",
        lambda max_width=1280, quality=75: (fake_jpeg, 1280, 720, "mock"),
    )

    # Without vision provider -> clear error.
    no_vision = make_analyze_screen(None)
    assert no_vision("what error?")["ok"] is False

    # With vision provider -> sends image bytes and returns analysis.
    seen: list[tuple[bytes, str, str]] = []

    def _fake_vision(img: bytes, mime: str, prompt: str) -> str:
        seen.append((img, mime, prompt))
        return "You have a SyntaxError on line 12."

    analyze = make_analyze_screen(_fake_vision)
    res = analyze("What error is on my screen?")
    assert res["ok"] is True
    assert "SyntaxError" in res["analysis"]
    assert res["resolution"] == "1280x720"
    assert seen[0][0] == fake_jpeg
    assert seen[0][1] == "image/jpeg"

    # take_screenshot saves safely inside screenshot_dir (strips directory traversal).
    shot = take_screenshot(r"..\..\evil_shot", screenshot_dir=tmp_path)
    assert shot["ok"] is True
    saved = Path(shot["path"])
    assert saved.parent == tmp_path
    assert saved.name == "evil_shot.jpg"
    assert saved.read_bytes() == fake_jpeg


def test_status_hud_update_truncates_and_queues() -> None:
    hud = StatusHUD("Victor", max_caption_chars=24)
    hud.update("listening", "This is a very long caption that should definitely truncate")
    state, caption = hud._updates.get_nowait()
    assert state == "LISTENING"
    assert len(caption) <= 24
    assert caption.endswith("…")


def test_doctor_reports_checks_without_exposing_key(capsys) -> None:
    secret = "SUPER_SECRET_KEY_12345"
    cfg = Settings(gemini_api_key=secret, llm_provider="hybrid")
    checks = run_doctor(cfg)
    assert len(checks) >= 8
    names = {c.name for c in checks}
    assert {"Python", "Gemini API", "Ollama", "Screen Vision", "Floating HUD"}.issubset(names)

    code = print_doctor_report(checks)
    out = capsys.readouterr().out
    assert code in {0, 1}
    assert secret not in out
    assert "VictorAI Doctor Report" in out
