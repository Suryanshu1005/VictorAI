from __future__ import annotations

from assistant.engine import AssistantEngine
from assistant.llm import LLMResponse, ToolCall
from assistant.registry import ToolRegistry, ToolSpec
from assistant.voice.loop import VoiceLoop
from test_engine import FakeProvider


class _FakeSTT:
    def __init__(self, transcripts: list[str]) -> None:
        self._transcripts = list(transcripts)

    def transcribe(self, audio: object, sample_rate: int = 16000) -> str:
        return self._transcripts.pop(0) if self._transcripts else ""


class _FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, stop_event=None) -> None:
        self.spoken.append(text)


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="lock_workstation",
            description="Lock PC",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True, "action": "locked"},
            risk_level="confirm",
        )
    )
    return reg


def test_voice_loop_empty_audio_and_local_greeting() -> None:
    tts = _FakeTTS()
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=FakeProvider([]),
        provider_mode="gemini",
        fast_path_enabled=True,
    )

    loop_none = VoiceLoop(
        engine=engine,
        stt=_FakeSTT([]),
        tts=tts,
        record_fn=lambda max_s: None,
    )
    assert loop_none.run_once() is None
    assert tts.spoken == []

    loop_hi = VoiceLoop(
        engine=engine,
        stt=_FakeSTT(["hi dude"]),
        tts=tts,
        record_fn=lambda max_s: [0.1, 0.2],
    )
    reply = loop_hi.run_once()
    assert reply is not None and len(reply.split()) <= 6
    assert len(tts.spoken) == 1
    assert tts.spoken[0] == reply


def test_voice_loop_confirmation_approves_and_denies() -> None:
    # Denied when user says "maybe" (ambiguous => safe cancel!)
    tts_deny = _FakeTTS()
    cloud_deny = FakeProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="fc_1", name="lock_workstation")]),
            LLMResponse(text="Okay, cancelled."),
        ]
    )
    engine_deny = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud_deny,
        provider_mode="gemini",
        fast_path_enabled=False,
    )
    loop_deny = VoiceLoop(
        engine=engine_deny,
        stt=_FakeSTT(["lock it", "maybe later"]),
        tts=tts_deny,
        record_fn=lambda max_s: [0.1],
    )
    reply_deny = loop_deny.run_once()
    assert reply_deny == "Okay, cancelled."
    assert cloud_deny.calls[1]["results"][0].result["cancelled"] is True
    assert any("Say yes to proceed" in s for s in tts_deny.spoken)

    # Approved when user says "yes confirm"
    tts_ok = _FakeTTS()
    cloud_ok = FakeProvider(
        [
            LLMResponse(tool_calls=[ToolCall(id="fc_1", name="lock_workstation")]),
            LLMResponse(text="Locked!"),
        ]
    )
    engine_ok = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud_ok,
        provider_mode="gemini",
        fast_path_enabled=False,
    )
    loop_ok = VoiceLoop(
        engine=engine_ok,
        stt=_FakeSTT(["lock it", "yes confirm"]),
        tts=tts_ok,
        record_fn=lambda max_s: [0.1],
    )
    reply_ok = loop_ok.run_once()
    assert reply_ok == "Locked!"
    assert cloud_ok.calls[1]["results"][0].result == {"ok": True, "action": "locked"}


def test_wake_ignores_background_and_supports_one_breath_and_followup() -> None:
    tts = _FakeTTS()
    cloud = FakeProvider(
        [
            LLMResponse(text="Opened Chrome."),
            LLMResponse(text="Volume is 50%."),
        ]
    )
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="gemini",
        fast_path_enabled=True,
    )
    loop = VoiceLoop(
        engine=engine,
        stt=_FakeSTT(
            [
                "Just chatting in the room",
                "Hey Victor, open Chrome please",
                "What's my volume right now?",
                "Thanks Victor!",
            ]
        ),
        tts=tts,
        record_fn=lambda max_s: [0.1],
        followup_seconds=8,
    )

    # Background speech without wake word -> ignored, zero LLM calls.
    matched, reply = loop.process_wake_utterance([0.1])
    assert matched is False
    assert reply is None
    assert len(cloud.calls) == 0

    # One-breath wake command -> executes immediately and opens follow-up window.
    matched2, reply2 = loop.process_wake_utterance([0.1])
    assert matched2 is True
    assert reply2 == "Opened Chrome."
    assert loop.in_followup is True

    # Follow-up without repeating wake word -> runs directly.
    reply3 = loop.process_followup_utterance([0.1])
    assert reply3 == "Volume is 50%."
    assert loop.in_followup is True

    # Closing phrase ("Thanks Victor!") ends follow-up cleanly.
    reply4 = loop.process_followup_utterance([0.1])
    assert reply4 in {"Anytime!", "You got it!", "Happy to help!"}
    assert loop.in_followup is False


def test_wake_only_triggers_chime_and_second_record() -> None:
    tts = _FakeTTS()
    chimes: list[str] = []
    record_calls = 0

    def _record(_max_s: int):
        nonlocal record_calls
        record_calls += 1
        return [0.2]

    cloud = FakeProvider([LLMResponse(text="Done.")])
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="gemini",
        fast_path_enabled=False,
    )
    loop = VoiceLoop(
        engine=engine,
        stt=_FakeSTT(["Hey Victor", "Tell me a fact"]),
        tts=tts,
        record_fn=_record,
        chime_fn=chimes.append,
    )

    matched, reply = loop.process_wake_utterance([0.1])
    assert matched is True
    assert reply == "Done."
    assert record_calls == 1
    assert "listen" in chimes


def test_trigger_manual_interrupts_speaking_and_thinking(monkeypatch) -> None:
    stopped = {"count": 0}
    monkeypatch.setattr(
        "assistant.voice.loop.stop_audio_playback",
        lambda: stopped.__setitem__("count", stopped["count"] + 1),
    )

    loop = VoiceLoop(
        engine=AssistantEngine(registry=_registry(), cloud_provider=FakeProvider([]), provider_mode="gemini"),
        stt=_FakeSTT([]),
        tts=_FakeTTS(),
        record_fn=lambda _max_s: None,
    )

    loop._state = "SPEAKING"
    loop.trigger_manual()
    assert loop._stop_speech.is_set() is True
    assert stopped["count"] == 1

    loop._stop_speech.clear()
    loop._state = "THINKING"
    loop.trigger_manual()
    assert loop._stop_speech.is_set() is True
    assert stopped["count"] == 2


def test_voice_loop_direct_audio_and_stt_fallback() -> None:
    import numpy as np

    class AudioCloud(FakeProvider):
        def __init__(self, responses: list[LLMResponse], fail_once: bool = False) -> None:
            super().__init__(responses)
            self.fail_once = fail_once
            self.audio_calls = 0

        def send_audio(self, audio_bytes: bytes, **kwargs) -> LLMResponse:
            self.audio_calls += 1
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("network blip")
            return self._responses.pop(0)

    tts = _FakeTTS()
    cloud = AudioCloud(
        [
            LLMResponse(text="Opened GitHub."),
            LLMResponse(text="Fallback reply."),
        ],
        fail_once=False,
    )
    engine = AssistantEngine(
        registry=_registry(),
        cloud_provider=cloud,
        provider_mode="hybrid",
        fast_path_enabled=False,
    )
    class _CountingSTT:
        def __init__(self, items: list[str]) -> None:
            self._items = list(items)
            self.calls = 0

        def transcribe(self, audio: object, sample_rate: int = 16000) -> str:
            self.calls += 1
            return self._items.pop(0) if self._items else ""

    stt = _CountingSTT(["fallback command"])
    loop = VoiceLoop(
        engine=engine,
        stt=stt,
        tts=tts,
        record_fn=lambda _max_s: np.zeros(8000, dtype=np.float32),
        direct_audio=True,
    )

    # First run uses direct audio — STT is completely skipped!
    reply = loop.run_once()
    assert reply == "Opened GitHub."
    assert cloud.audio_calls == 1
    assert stt.calls == 0

    # If direct audio fails, gracefully falls back to local STT.
    cloud.fail_once = True
    reply2 = loop.run_once()
    assert reply2 == "Fallback reply."
    assert cloud.audio_calls == 2
    assert stt.calls == 1

