from __future__ import annotations

from assistant.voice.text_utils import parse_spoken_confirmation, prepare_for_speech


def test_prepare_for_speech_strips_markdown_and_urls() -> None:
    raw = (
        "## Storage Report\n"
        "- **nvidia_cache**: `6.3 GB` — safe to clear\n"
        "- Check [docs](https://example.com/a/b) or https://foo.bar/baz\n"
        "```powershell\nrm -rf stuff\n```\n"
    )
    spoken = prepare_for_speech(raw)
    assert "##" not in spoken
    assert "**" not in spoken
    assert "`" not in spoken
    assert "https://" not in spoken
    assert "docs" in spoken
    assert "nvidia_cache" in spoken
    assert "code block omitted" in spoken


def test_prepare_for_speech_strips_emojis() -> None:
    spoken = prepare_for_speech("Let me check! 🚀 All done 🔄✅👍")
    assert "🚀" not in spoken
    assert "🔄" not in spoken
    assert "✅" not in spoken
    assert "👍" not in spoken
    assert "All done" in spoken


def test_prepare_for_speech_truncates_long_text() -> None:
    text = "Sentence one is short. " * 60
    spoken = prepare_for_speech(text, max_chars=200)
    assert len(spoken) <= 203


def test_parse_spoken_confirmation() -> None:
    assert parse_spoken_confirmation("yes please") is True
    assert parse_spoken_confirmation("Yeah, go ahead.") is True
    assert parse_spoken_confirmation("confirm") is True

    assert parse_spoken_confirmation("no") is False
    assert parse_spoken_confirmation("cancel that") is False
    assert parse_spoken_confirmation("no, do not do it") is False
    assert parse_spoken_confirmation("never mind") is False

    # Ambiguous or empty must return None (treated as cancelled safely).
    assert parse_spoken_confirmation("") is None
    assert parse_spoken_confirmation("maybe later") is None
    assert parse_spoken_confirmation("what does that do") is None


def test_split_sentences_avoids_dead_gaps_on_short_replies() -> None:
    from assistant.voice.tts import _split_sentences

    short = "Hello! I'm Jarvis. How can I help you today?"
    assert _split_sentences(short) == [short]

    long_text = (
        "Hello! "
        + "This is a detailed storage finding about your Windows system caches. " * 6
    )
    chunks = _split_sentences(long_text)
    assert len(chunks) >= 2
    assert not chunks[0].strip() == "Hello!"  # tiny greeting merged with next sentence


def test_kokoro_voice_lang_and_fallback() -> None:
    from assistant.voice.tts import FallbackTTS, _voice_to_lang

    assert _voice_to_lang("am_michael") == "en-us"
    assert _voice_to_lang("bm_george") == "en-gb"
    assert _voice_to_lang("bf_emma") == "en-gb"

    spoken: list[str] = []

    class _FailPrimary:
        def speak(self, text: str, stop_event=None) -> None:
            raise FileNotFoundError("missing model")

    class _OkFallback:
        last_ttfa_ms = 42

        def speak(self, text: str, stop_event=None) -> None:
            spoken.append(text)

    tts = FallbackTTS(primary=_FailPrimary(), fallback=_OkFallback())
    tts.speak("Hello local fallback")
    assert spoken == ["Hello local fallback"]
    assert tts.last_ttfa_ms == 42


def test_parse_voice_spec_single_and_blend() -> None:
    from assistant.voice.tts import _parse_voice_spec

    assert _parse_voice_spec("am_michael") == [("am_michael", 1.0)]
    blend = _parse_voice_spec("am_michael:0.7, bm_george:0.3")
    assert len(blend) == 2
    assert blend[0][0] == "am_michael"
    assert abs(blend[0][1] - 0.7) < 1e-6
    assert blend[1][0] == "bm_george"
    assert abs(blend[1][1] - 0.3) < 1e-6
