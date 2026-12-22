from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_NON_WORD_EDGE_RE = re.compile(r"^[\s,.;:!?\"'\-–—]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Common Whisper phonetic variants when hearing "Victor" / "hey".
_PHRASE_ALIASES: dict[str, tuple[str, ...]] = {
    "victor": ("victor", "viktor", "vicktor", "victoria", "victer", "vector", "hector", "vicker"),
    "hey": ("hey", "hay", "a", "okay", "ok", "hi", "ei", "ay"),
}

_EXIT_FOLLOWUP_RE = re.compile(
    r"^(ok|okay|k|thanks|thank\s+you|thx|ty|got\s+it|all\s+good|sounds\s+good|nothing|nope|no\s+thanks|that'?s\s+all|bye|stop|never\s*mind|nevermind|go\s+to\s+sleep)(?:[\s,]+(?:victor|jarvis|dude|bro|buddy|man))?[!?.]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WakeMatch:
    matched: bool
    phrase: str = ""
    command: str = ""


def _build_phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [w for w in re.split(r"\s+", phrase.strip().lower()) if w]
    parts: list[str] = []
    for word in words:
        aliases = _PHRASE_ALIASES.get(word)
        if aliases:
            parts.append("(?:" + "|".join(re.escape(a) for a in aliases) + ")")
        else:
            parts.append(re.escape(word))
    # Must appear at the start of the utterance (after optional filler/punctuation),
    # so mentioning "Victor Hugo wrote a book" mid-sentence does not falsely trigger.
    joined = r"[\s,.;:!?]+".join(parts)
    return re.compile(rf"^\s*[,.;:!?\"'\-]*\s*({joined})(?:\b|[\s,.;:!?]|$)(.*)$", re.IGNORECASE | re.DOTALL)


def match_wake_phrase(
    transcript: str,
    wake_phrases: Sequence[str] = ("hey victor", "ok victor", "hi victor"),
) -> WakeMatch:
    """Match a wake phrase at the start of `transcript` and return any trailing command."""
    cleaned = _MULTI_SPACE_RE.sub(" ", transcript).strip()
    if not cleaned:
        return WakeMatch(matched=False)

    # Check longest phrases first so "hey victor" beats bare "victor".
    ordered = sorted((p.strip() for p in wake_phrases if p.strip()), key=len, reverse=True)
    for phrase in ordered:
        pattern = _build_phrase_pattern(phrase)
        match = pattern.match(cleaned)
        if match:
            remainder = _NON_WORD_EDGE_RE.sub("", match.group(2) or "").strip()
            return WakeMatch(matched=True, phrase=phrase.lower(), command=remainder)

    return WakeMatch(matched=False)


def is_exit_followup_phrase(transcript: str) -> bool:
    """Return True for short closing phrases that should end the follow-up window."""
    return bool(_EXIT_FOLLOWUP_RE.match(transcript.strip()))


class OpenWakeWordDetector:
    """Optional ultra-low-CPU ONNX wake-word detector (e.g. 'hey_jarvis' or custom .onnx)."""

    CHUNK_SAMPLES = 1280  # 80ms @ 16kHz expected by openWakeWord

    def __init__(
        self,
        model_name_or_path: str = "hey_jarvis",
        *,
        threshold: float = 0.5,
    ) -> None:
        self._model_spec = model_name_or_path.strip() or "hey_jarvis"
        self._threshold = threshold
        self._model: object | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        import openwakeword
        from openwakeword.model import Model

        if self._model_spec.lower().endswith(".onnx"):
            model_paths = [self._model_spec]
        else:
            openwakeword.utils.download_models(model_names=[self._model_spec])
            model_paths = [self._model_spec]

        self._model = Model(wakeword_models=model_paths, inference_framework="onnx")

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset()  # type: ignore[attr-defined]

    def feed(self, pcm_int16_chunk: object) -> tuple[bool, float]:
        """Feed 1280 int16 samples at 16 kHz; return (triggered, max_score)."""
        self.load()
        preds = self._model.predict(pcm_int16_chunk)  # type: ignore[attr-defined]
        best = max((float(v) for v in preds.values()), default=0.0) if isinstance(preds, dict) else 0.0
        if best >= self._threshold:
            self.reset()
            return True, best
        return False, best
