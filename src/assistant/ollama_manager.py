from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests


def _find_ollama_exe() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if sys.platform == "win32":
        candidates = [
            Path(r"D:\Ollama\ollama.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        ]
        for path in candidates:
            if path.is_file():
                return str(path)
    return None


def is_server_up(base_url: str, timeout: float = 0.6) -> bool:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return bool(resp.ok)
    except Exception:
        return False


class OllamaServerManager:
    """Auto-starts a hidden local `ollama serve` when needed and cleans it up on exit."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        *,
        llm_library: str = "vulkan",
        keep_alive: str = "10m",
        auto_start: bool = True,
        warmup: bool = True,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._llm_library = llm_library.strip()
        self._keep_alive = keep_alive
        self._auto_start = auto_start
        self._warmup = warmup
        self._proc: subprocess.Popen[Any] | None = None
        self._atexit_registered = False

    @property
    def started_by_us(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_running(self, wait_seconds: float = 12.0) -> bool:
        """Return True if Ollama is reachable (starting it hidden if configured)."""
        if is_server_up(self._base_url):
            if self._warmup:
                self._warmup_in_background()
            return True

        if not self._auto_start:
            return False

        exe = _find_ollama_exe()
        if exe is None:
            print("  [ollama] Could not find ollama executable on PATH.")
            return False

        env = dict(os.environ)
        if self._llm_library:
            env["OLLAMA_LLM_LIBRARY"] = self._llm_library

        kwargs: dict[str, Any] = {
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]

        lib_note = f" ({self._llm_library})" if self._llm_library else ""
        print(f"  [ollama] Starting local server in background{lib_note}...")
        self._proc = subprocess.Popen([exe, "serve"], **kwargs)

        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                print("  [ollama] Server exited unexpectedly.")
                self._proc = None
                return False
            if is_server_up(self._base_url, timeout=0.8):
                if self._warmup:
                    self._warmup_in_background()
                return True
            time.sleep(0.4)

        print("  [ollama] Timed out waiting for server; falling back to cloud.")
        return False

    def _warmup_in_background(self) -> None:
        def _ping() -> None:
            try:
                requests.post(
                    f"{self._base_url}/api/chat",
                    json={
                        "model": self._model,
                        "messages": [],
                        "stream": False,
                        "keep_alive": self._keep_alive,
                        "options": {"num_ctx": 2048},
                    },
                    timeout=60,
                )
            except Exception:
                pass

        threading.Thread(target=_ping, daemon=True).start()

    def stop(self) -> None:
        """Terminate Ollama ONLY if this manager spawned it."""
        if self._proc is None:
            return
        if self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
