from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable


def _parse_win32_vks(hotkey: str) -> list[int] | None:
    """Map simple hotkey strings like '<ctrl>+<space>' to Win32 virtual-key codes."""
    vk_map = {
        "<ctrl>": 0x11,   # VK_CONTROL (matches left OR right Ctrl)
        "<alt>": 0x12,    # VK_MENU
        "<shift>": 0x10,  # VK_SHIFT
        "<space>": 0x20,  # VK_SPACE
        "<esc>": 0x1B,    # VK_ESCAPE
        "<enter>": 0x0D,  # VK_RETURN
    }
    parts = [p.strip().lower() for p in hotkey.split("+") if p.strip()]
    if not parts:
        return None
    vks: list[int] = []
    for part in parts:
        if part in vk_map:
            vks.append(vk_map[part])
        elif len(part) == 1 and part.isalnum():
            vks.append(ord(part.upper()))
        else:
            return None
    return vks


class GlobalHotkeyListener:
    """Reliable global hotkey listener (Win32 GetAsyncKeyState polling, pynput fallback)."""

    def __init__(
        self,
        hotkey: str,
        on_press: Callable[[], None],
        *,
        debounce_seconds: float = 0.35,
    ) -> None:
        self._hotkey = hotkey
        self._on_press = on_press
        self._debounce = debounce_seconds
        self._last_fire = 0.0
        self._listener: object | None = None
        self._poll_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def _handle(self) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last_fire < self._debounce:
                return
            self._last_fire = now
        self._on_press()

    def _poll_win32(self, vks: list[int]) -> None:
        user32 = ctypes.windll.user32
        was_down = False
        while not self._stop.is_set():
            is_down = all((user32.GetAsyncKeyState(vk) & 0x8000) != 0 for vk in vks)
            if is_down and not was_down:
                threading.Thread(target=self._handle, daemon=True).start()
            was_down = is_down
            self._stop.wait(0.03)

    def start(self) -> None:
        self._stop.clear()
        if sys.platform == "win32":
            vks = _parse_win32_vks(self._hotkey)
            if vks:
                self._poll_thread = threading.Thread(
                    target=self._poll_win32,
                    args=(vks,),
                    name="victor-hotkey",
                    daemon=True,
                )
                self._poll_thread.start()
                return

        from pynput import keyboard

        listener = keyboard.GlobalHotKeys({self._hotkey: self._handle})
        listener.daemon = True
        listener.start()
        self._listener = listener

    def stop(self) -> None:
        self._stop.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=0.5)
            self._poll_thread = None
        if self._listener is not None:
            try:
                self._listener.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._listener = None
