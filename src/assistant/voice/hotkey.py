from __future__ import annotations

import threading
import time
from collections.abc import Callable


class GlobalHotkeyListener:
    """Listens for a global hotkey combo (e.g. '<ctrl>+<space>') with debounce."""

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
        self._lock = threading.Lock()

    def _handle(self) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last_fire < self._debounce:
                return
            self._last_fire = now
        self._on_press()

    def start(self) -> None:
        from pynput import keyboard

        listener = keyboard.GlobalHotKeys({self._hotkey: self._handle})
        listener.daemon = True
        listener.start()
        self._listener = listener

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._listener = None
