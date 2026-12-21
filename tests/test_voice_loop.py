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
