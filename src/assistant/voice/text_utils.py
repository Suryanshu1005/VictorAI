from __future__ import annotations

import re

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s+", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"[*~]+")
_UNDERLINE_EMPH_RE = re.compile(r"(?<!\w)_+|_+(?!\w)|__+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_YES_PHRASES = (
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "confirm",
    "confirmed",
    "go ahead",
    "do it",
    "proceed",
    "approved",
    "approve",
    "okay do it",
    "ok do it",
)
_NO_PHRASES = (
    "no",
    "nope",
    "nah",
    "cancel",
    "stop",
    "abort",
    "don't",
    "do not",
    "never mind",
    "nevermind",
    "skip",
)


def prepare_for_speech(text: str, *, max_chars: int = 700) -> str:
    """Clean markdown/code/URLs so TTS reads responses naturally."""
    cleaned = _CODE_BLOCK_RE.sub(" (code block omitted). ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("link", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADER_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _EMPHASIS_RE.sub("", cleaned)
    cleaned = _UNDERLINE_EMPH_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", ", ")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    if len(cleaned) > max_chars:
        cutoff = cleaned.rfind(".", 0, max_chars)
        cleaned = cleaned[: cutoff + 1] if cutoff > max_chars // 2 else cleaned[:max_chars].rstrip() + "..."
    return cleaned


def parse_spoken_confirmation(transcript: str) -> bool | None:
    """Return True for clear yes, False for clear no, None for ambiguous speech."""
    normalized = re.sub(r"[^a-z0-9'\s]", " ", transcript.lower())
    normalized = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    if not normalized:
        return None

    # Check negatives first so phrases like "no, don't do it" always cancel safely.
    for phrase in _NO_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", normalized):
            return False

    for phrase in _YES_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", normalized):
            return True

    return None
