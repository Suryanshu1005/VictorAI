from __future__ import annotations

from assistant.voice import audio_io
from assistant.voice.wake import is_exit_followup_phrase, match_wake_phrase


def test_match_wake_phrase_wake_only_and_variants() -> None:
    for text in (
        "Hey Victor",
        "hey, victor!",
        "Hey Viktor.",
        "Hey Vector",
        "Hey Hector",
        "OK Victor",
        "Hi Victor?",
    ):
        m = match_wake_phrase(text)
        assert m.matched is True, f"Expected match for {text!r}"
        assert m.command == ""


def test_match_wake_phrase_one_breath_command() -> None:
    m = match_wake_phrase("Hey Victor, open Chrome and go to GitHub.")
    assert m.matched is True
    assert m.phrase == "hey victor"
    assert m.command == "open Chrome and go to GitHub."


def test_match_wake_phrase_rejects_mid_sentence_and_unrelated() -> None:
    assert match_wake_phrase("Victor Hugo wrote a book.").matched is False
    assert match_wake_phrase("What's the weather today?").matched is False
    assert match_wake_phrase("I asked Victor earlier.").matched is False
    assert match_wake_phrase("").matched is False


def test_match_wake_phrase_custom_list() -> None:
    m = match_wake_phrase("Hey Jarvis, check my RAM", ("hey jarvis",))
    assert m.matched is True
    assert m.phrase == "hey jarvis"
    assert m.command == "check my RAM"


def test_is_exit_followup_phrase() -> None:
    assert is_exit_followup_phrase("Thanks!") is True
    assert is_exit_followup_phrase("Okay, Victor.") is True
    assert is_exit_followup_phrase("that's all") is True
    assert is_exit_followup_phrase("What is my volume?") is False


def test_resolve_input_device(monkeypatch) -> None:
    monkeypatch.setattr(
        audio_io,
        "list_input_devices",
        lambda: [
            {"index": 1, "name": "Microphone (LIVEY 410DMC Plus)", "channels": 1, "default": True},
            {"index": 3, "name": "Microphone Array (Intel Smart Sound)", "channels": 2, "default": False},
        ],
    )
    # Explicit index wins over name
    idx, label = audio_io.resolve_input_device(3, "LIVEY")
    assert idx == 3
    assert "3" in label

    # Name substring matches case-insensitively
    idx2, label2 = audio_io.resolve_input_device(None, "intel")
    assert idx2 == 3
    assert "Intel" in label2

    # Unmatched falls back to system default
    idx3, label3 = audio_io.resolve_input_device(None, "nonexistent_mic")
    assert idx3 is None
    assert "default" in label3.lower()
