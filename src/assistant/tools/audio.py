from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Any, Iterator

from assistant.registry import ToolSpec


@contextmanager
def _endpoint_volume() -> Iterator[Any]:
    """Yield the Windows master IAudioEndpointVolume interface."""
    if sys.platform != "win32":
        raise RuntimeError("Volume control is only supported on Windows.")

    import comtypes
    from ctypes import POINTER, cast
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    comtypes.CoInitialize()
    try:
        speakers = AudioUtilities.GetSpeakers()
        if speakers is None:
            raise RuntimeError("No default audio output device found.")

        # Support both newer pycaw (EndpointVolume property) and older Activate() API.
        if hasattr(speakers, "EndpointVolume"):
            volume = speakers.EndpointVolume
        else:
            interface = speakers.Activate(
                IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None
            )
            volume = cast(interface, POINTER(IAudioEndpointVolume))
        yield volume
    finally:
        comtypes.CoUninitialize()


def get_volume() -> dict[str, Any]:
    """Return current Windows master volume (0-100) and mute state."""
    with _endpoint_volume() as volume:
        level = round(volume.GetMasterVolumeLevelScalar() * 100)
        muted = bool(volume.GetMute())
    return {"ok": True, "volume_percent": level, "muted": muted}


def set_volume(level: int) -> dict[str, Any]:
    """Set Windows master volume to an integer percentage between 0 and 100."""
    clamped = max(0, min(100, int(level)))
    with _endpoint_volume() as volume:
        volume.SetMasterVolumeLevelScalar(clamped / 100.0, None)
        actual = round(volume.GetMasterVolumeLevelScalar() * 100)
        muted = bool(volume.GetMute())
    return {"ok": True, "volume_percent": actual, "muted": muted}


def toggle_mute() -> dict[str, Any]:
    """Toggle Windows master audio mute state."""
    with _endpoint_volume() as volume:
        new_state = 0 if volume.GetMute() else 1
        volume.SetMute(new_state, None)
        level = round(volume.GetMasterVolumeLevelScalar() * 100)
    return {"ok": True, "volume_percent": level, "muted": bool(new_state)}


def get_audio_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="get_volume",
            description="Get the current Windows master speaker volume (0-100) and mute status.",
            parameters={"type": "object", "properties": {}},
            handler=get_volume,
            risk_level="safe",
        ),
        ToolSpec(
            name="set_volume",
            description="Set the Windows master speaker volume to a percentage from 0 to 100.",
            parameters={
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "Target volume percentage between 0 and 100.",
                    }
                },
                "required": ["level"],
            },
            handler=set_volume,
            risk_level="safe",
        ),
        ToolSpec(
            name="toggle_mute",
            description="Mute or unmute the Windows master speaker audio.",
            parameters={"type": "object", "properties": {}},
            handler=toggle_mute,
            risk_level="safe",
        ),
    ]
