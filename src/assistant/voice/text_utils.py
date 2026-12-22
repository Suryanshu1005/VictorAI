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
_EMOJI_RE = re.compile(
    "["
    "\U0001f1e0-\U0001f1ff"  # flags
    "\U0001f300-\U0001f5ff"  # symbols & pictographs
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"  # supplemental symbols & pictographs
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\u2600-\u26ff"          # misc symbols
    "\u2700-\u27bf"          # dingbats
    "\ufe0f"                 # variation selector
    "\u200d"                 # zero-width joiner
    "]+",
    flags=re.UNICODE,
)
# Skip ambiguous single-letter numerals ("I", "V", "X") so pronouns/letters stay untouched.
_ROMAN_NUMERAL_MAP: dict[str, str] = {
    "II": "2",
    "III": "3",
    "IV": "4",
    "VI": "6",
    "VII": "7",
    "VIII": "8",
    "IX": "9",
    "XI": "11",
    "XII": "12",
    "XIII": "13",
    "XIV": "14",
    "XV": "15",
    "XVI": "16",
}
_ROMAN_NUMERAL_RE = re.compile(
    r"(\b[A-Za-z]{2,}\s)(XVI|XV|XIV|XIII|XII|VIII|VII|III|XI|IX|VI|IV|II)\b"
)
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
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = _ROMAN_NUMERAL_RE.sub(lambda m: f"{m.group(1)}{_ROMAN_NUMERAL_MAP[m.group(2)]}", cleaned)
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
