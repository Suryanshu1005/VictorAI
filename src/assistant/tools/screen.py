from __future__ import annotations

import ctypes
import io
import os
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from assistant.registry import ToolSpec

DEFAULT_SCREENSHOT_DIR = Path("data/screenshots")


def _encode_rgb_to_jpeg(
    rgb_array: object,
    *,
    max_width: int = 1280,
    quality: int = 75,
) -> tuple[bytes, int, int]:
    """Resize (if wider than max_width) and encode an HxWx3 uint8 RGB array to JPEG via PyAV."""
    import av
    import numpy as np

    arr = np.asarray(rgb_array, dtype=np.uint8)
    height, width = arr.shape[:2]

    frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
    if max_width > 0 and width > max_width:
        new_h = max(2, int(round(height * (max_width / width))) & ~1)
        new_w = max_width & ~1
        frame = frame.reformat(width=new_w, height=new_h, format="yuvj420p")
        out_w, out_h = new_w, new_h
    else:
        out_w = max(2, width & ~1)
        out_h = max(2, height & ~1)
        frame = frame.reformat(width=out_w, height=out_h, format="yuvj420p")

    # Encode raw JPEG directly via CodecContext (avoids image2 muxer filename errors on BytesIO).
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width = out_w
    codec.height = out_h
    codec.pix_fmt = "yuvj420p"
    from fractions import Fraction

    codec.time_base = Fraction(1, 1)
    # Map quality 1..100 -> qscale 31..2 (lower = sharper).
    qscale = max(2, min(31, int(round(31 - (max(1, min(100, quality)) / 100.0) * 29))))
    codec.qmin = qscale
    codec.qmax = qscale

    buf = io.BytesIO()
    for packet in codec.encode(frame):
        buf.write(bytes(packet))
    for packet in codec.encode(None):
        buf.write(bytes(packet))
    return buf.getvalue(), out_w, out_h


def _grab_screen_rgb_win32() -> object:
    """Capture the primary monitor as an HxWx3 uint8 RGB numpy array via Win32 GDI."""
    import numpy as np

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    try:
        # Ensure real pixel dimensions on scaled laptop displays.
        user32.SetProcessDPIAware()
    except Exception:
        pass

    width = int(user32.GetSystemMetrics(0))
    height = int(user32.GetSystemMetrics(1))
    if width <= 0 or height <= 0:
        raise RuntimeError("Could not determine screen dimensions.")

    hdc_screen = user32.GetDC(0)
    if not hdc_screen:
        raise RuntimeError("GetDC(0) failed.")

    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
    old_obj = gdi32.SelectObject(hdc_mem, hbmp)

    SRCCOPY = 0x00CC0020
    CAPTUREBLT = 0x40000000
    try:
        ok = gdi32.BitBlt(hdc_mem, 0, 0, width, height, hdc_screen, 0, 0, SRCCOPY | CAPTUREBLT)
        if not ok:
            raise RuntimeError("BitBlt screen capture failed.")

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32),
                ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16),
                ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32),
                ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32),
                ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        buf = ctypes.create_string_buffer(width * height * 4)
        rows = gdi32.GetDIBits(hdc_mem, hbmp, 0, height, buf, ctypes.byref(bmi), 0)
        if rows != height:
            raise RuntimeError(f"GetDIBits returned {rows} rows (expected {height}).")
    finally:
        gdi32.SelectObject(hdc_mem, old_obj)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)

    bgra = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
    return bgra[:, :, [2, 1, 0]].copy()


def capture_screen_jpeg(*, max_width: int = 1280, quality: int = 75) -> tuple[bytes, int, int, str]:
    """Capture the primary monitor as compact JPEG bytes (uses mss if installed, else Win32 GDI)."""
    backend = "win32-gdi"
    rgb: object | None = None

    try:
        import mss  # type: ignore[import-not-found]
        import numpy as np

        with mss.mss() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(monitor)
            bgra = np.asarray(shot, dtype=np.uint8)
            rgb = bgra[:, :, [2, 1, 0]].copy()
            backend = "mss"
    except ImportError:
        pass

    if rgb is None:
        if sys.platform != "win32":
            raise RuntimeError("Screen capture requires `mss` on non-Windows platforms.")
        rgb = _grab_screen_rgb_win32()

    jpeg_bytes, out_w, out_h = _encode_rgb_to_jpeg(rgb, max_width=max_width, quality=quality)
    return jpeg_bytes, out_w, out_h, backend


def take_screenshot(filename: str = "", screenshot_dir: Path = DEFAULT_SCREENSHOT_DIR) -> dict[str, Any]:
    """Save a JPEG screenshot of the primary monitor under `data/screenshots/`."""
    try:
        jpeg_bytes, width, height, backend = capture_screen_jpeg(max_width=1920, quality=85)
    except Exception as exc:
        return {"ok": False, "error": f"Screenshot failed ({type(exc).__name__}): {exc}"}

    screenshot_dir.mkdir(parents=True, exist_ok=True)
    raw_name = os.path.basename(filename.strip()) if filename.strip() else ""
    if raw_name:
        if not raw_name.lower().endswith((".jpg", ".jpeg")):
            raw_name = f"{raw_name}.jpg"
        out_name = raw_name
    else:
        out_name = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

    out_path = screenshot_dir / out_name
    out_path.write_bytes(jpeg_bytes)
    return {
        "ok": True,
        "path": str(out_path),
        "width": width,
        "height": height,
        "size_kb": round(len(jpeg_bytes) / 1024, 1),
        "backend": backend,
    }


VisionFn = Callable[[bytes, str, str], str]


def make_analyze_screen(vision_fn: VisionFn | None = None) -> Callable[..., dict[str, Any]]:
    """Build the `analyze_screen` tool bound to a vision callable (e.g. GeminiProvider.describe_image)."""

    def analyze_screen(
        question: str = "Describe briefly what is currently on my screen and highlight any visible error or actionable next step.",
    ) -> dict[str, Any]:
        if vision_fn is None:
            return {
                "ok": False,
                "error": "Screen vision requires a Gemini cloud provider (set GEMINI_API_KEY in .env).",
            }
        started = time.monotonic()
        try:
            jpeg_bytes, width, height, backend = capture_screen_jpeg(max_width=1280, quality=75)
        except Exception as exc:
            return {"ok": False, "error": f"Screen capture failed ({type(exc).__name__}): {exc}"}

        prompt = (
            f"User question about their current PC screen: {question.strip()}\n"
            "Be concise (1-3 short sentences unless explaining an error or code). "
            "No emojis or markdown filler."
        )
        try:
            answer = vision_fn(jpeg_bytes, "image/jpeg", prompt).strip()
        except Exception as exc:
            return {"ok": False, "error": f"Vision analysis failed ({type(exc).__name__}): {exc}"}

        return {
            "ok": True,
            "analysis": answer,
            "resolution": f"{width}x{height}",
            "size_kb": round(len(jpeg_bytes) / 1024, 1),
            "backend": backend,
            "duration_ms": round((time.monotonic() - started) * 1000),
        }

    return analyze_screen


def get_screen_tools(vision_fn: VisionFn | None = None) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="analyze_screen",
            description=(
                "Take a quick screenshot and inspect what is currently on the user's screen using "
                "Gemini Vision. Use whenever the user asks 'what is on my screen', 'look at my screen', "
                "'read this error', 'explain this window', or 'summarize what I'm looking at'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "What to check or explain on the screen.",
                    }
                },
            },
            handler=make_analyze_screen(vision_fn),
            risk_level="safe",
        ),
        ToolSpec(
            name="take_screenshot",
            description="Capture and save a screenshot of the primary monitor to data/screenshots/.",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Optional filename (auto-timestamped if omitted).",
                    }
                },
            },
            handler=take_screenshot,
            risk_level="safe",
        ),
    ]
