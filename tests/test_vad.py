from __future__ import annotations

from assistant.voice.vad import EndOfSpeechDetector


class _ScriptedScorer:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self._idx = 0

    def reset(self) -> None:
        self._idx = 0

    def score(self, chunk: object) -> float:
        val = self._scores[self._idx] if self._idx < len(self._scores) else 0.0
        self._idx += 1
        return val


def test_vad_ignores_blip_and_stops_after_initial_timeout() -> None:
    # 2 speech chunks (64ms < min_speech_ms=160ms), then silence.
    scorer = _ScriptedScorer([0.9, 0.9] + [0.0] * 30)
    vad = EndOfSpeechDetector(
        scorer,
        chunk_ms=32,
        min_speech_ms=160,
        silence_ms=160,
        initial_timeout_ms=320,
        max_record_ms=5000,
    )
    stopped = False
    for _ in range(10):
        if vad.feed([0.0]):
            stopped = True
            break
    assert stopped is True
    assert vad.speech_started is False


def test_vad_detects_speech_then_trailing_silence() -> None:
    # 6 chunks speech (192ms >= 160ms), then 5 chunks silence (160ms >= 160ms).
    scorer = _ScriptedScorer([0.9] * 6 + [0.1] * 10)
    vad = EndOfSpeechDetector(
        scorer,
        chunk_ms=32,
        min_speech_ms=160,
        silence_ms=160,
        initial_timeout_ms=3000,
        max_record_ms=5000,
    )
    steps = 0
    while steps < 20:
        steps += 1
        if vad.feed([0.0]):
            break
    assert vad.speech_started is True
    assert steps == 11  # 6 speech + 5 silence


def test_vad_stops_at_max_record_ms() -> None:
    scorer = _ScriptedScorer([0.9] * 50)
    vad = EndOfSpeechDetector(
        scorer,
        chunk_ms=100,
        min_speech_ms=100,
        silence_ms=500,
        max_record_ms=400,
    )
    steps = 0
    while steps < 10:
        steps += 1
        if vad.feed([0.0]):
            break
    assert steps == 4


def test_collect_utterance_trims_leading_silence_with_preroll() -> None:
    import numpy as np

    from assistant.voice.audio_io import _collect_utterance

    # 20 silent chunks, then 6 speech chunks, then 5 trailing silent chunks.
    scorer = _ScriptedScorer([0.0] * 20 + [0.9] * 6 + [0.0] * 5)
    vad = EndOfSpeechDetector(
        scorer,
        chunk_ms=32,
        min_speech_ms=160,
        silence_ms=160,
        initial_timeout_ms=5000,
        max_record_ms=5000,
    )
    chunks = iter([np.ones(4, dtype=np.float32) * i for i in range(40)])
    out = _collect_utterance(lambda: next(chunks), vad, quiet=True, pre_roll_frames=2)
    assert out is not None
    arr = np.asarray(out)
    # 2 pre-roll frames (indices 18, 19) + 6 speech (20..25) + 5 trailing (26..30) = 13 frames * 4 samples.
    assert arr.size == 13 * 4
    assert arr[0] == 18.0
