from __future__ import annotations

import queue
import threading
from collections.abc import Callable

_STATE_COLORS: dict[str, tuple[str, str]] = {
    "IDLE": ("#64748b", "Ready"),
    "LISTENING": ("#22d3ee", "Listening..."),
    "THINKING": ("#f59e0b", "Thinking..."),
    "SPEAKING": ("#10b981", "Speaking"),
}


class StatusHUD:
    """Compact frameless always-on-top floating status pill (pure stdlib tkinter, 0 VRAM)."""

    def __init__(
        self,
        assistant_name: str = "Victor",
        *,
        on_click: Callable[[], None] | None = None,
        max_caption_chars: int = 56,
    ) -> None:
        self._name = assistant_name.upper()
        self._on_click = on_click
        self._max_caption_chars = max(20, max_caption_chars)
        self._updates: queue.Queue[tuple[str, str]] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    def start(self) -> bool:
        """Start the HUD on a daemon thread; returns False cleanly if Tk is unavailable."""
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="victor-hud", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.5)
        return self._thread.is_alive()

    def update(self, state: str, caption: str = "") -> None:
        """Thread-safe state/caption update."""
        cleaned = " ".join(caption.split())
        if len(cleaned) > self._max_caption_chars:
            cleaned = cleaned[: self._max_caption_chars - 1].rstrip() + "…"
        self._updates.put((state.upper(), cleaned))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        try:
            import tkinter as tk
        except Exception:
            self._ready.set()
            return

        try:
            root = tk.Tk()
            root.title(f"{self._name} HUD")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            try:
                root.attributes("-alpha", 0.92)
            except Exception:
                pass

            bg = "#0f172a"
            border = "#334155"
            text_fg = "#f8fafc"
            sub_fg = "#cbd5e1"
            root.configure(bg=border)

            frame = tk.Frame(root, bg=bg, padx=14, pady=8)
            frame.pack(padx=1, pady=1)

            top_row = tk.Frame(frame, bg=bg)
            top_row.pack(anchor="w")

            dot = tk.Canvas(top_row, width=12, height=12, bg=bg, highlightthickness=0)
            dot_oval = dot.create_oval(1, 1, 11, 11, fill="#64748b", outline="")
            dot.pack(side="left", padx=(0, 8))

            status_lbl = tk.Label(
                top_row,
                text=f"{self._name} • Ready",
                bg=bg,
                fg=text_fg,
                font=("Segoe UI", 9, "bold"),
            )
            status_lbl.pack(side="left")

            caption_lbl = tk.Label(
                frame,
                text="Say 'Hey Victor' or click here",
                bg=bg,
                fg=sub_fg,
                font=("Segoe UI", 8),
                anchor="w",
            )
            caption_lbl.pack(anchor="w", pady=(2, 0))

            # Place centered near top of screen.
            root.update_idletasks()
            screen_w = root.winfo_screenwidth()
            win_w = max(220, root.winfo_reqwidth())
            x = max(12, (screen_w - win_w) // 2)
            root.geometry(f"{win_w}x{root.winfo_reqheight()}+{x}+18")

            drag = {"x": 0, "y": 0, "moved": False}

            def _press(event: object) -> None:
                drag["x"] = getattr(event, "x_root", 0) - root.winfo_x()
                drag["y"] = getattr(event, "y_root", 0) - root.winfo_y()
                drag["moved"] = False

            def _motion(event: object) -> None:
                nx = getattr(event, "x_root", 0) - drag["x"]
                ny = getattr(event, "y_root", 0) - drag["y"]
                if abs(nx - root.winfo_x()) > 3 or abs(ny - root.winfo_y()) > 3:
                    drag["moved"] = True
                root.geometry(f"+{nx}+{ny}")

            def _release(_event: object) -> None:
                if not drag["moved"] and self._on_click is not None:
                    self._on_click()

            for widget in (frame, top_row, dot, status_lbl, caption_lbl):
                widget.bind("<ButtonPress-1>", _press)
                widget.bind("<B1-Motion>", _motion)
                widget.bind("<ButtonRelease-1>", _release)

            def _poll() -> None:
                if self._stop.is_set():
                    root.quit()
                    root.destroy()
                    return
                latest: tuple[str, str] | None = None
                while True:
                    try:
                        latest = self._updates.get_nowait()
                    except queue.Empty:
                        break
                if latest is not None:
                    state, caption = latest
                    color, label = _STATE_COLORS.get(state, ("#64748b", state.title()))
                    dot.itemconfig(dot_oval, fill=color)
                    status_lbl.config(text=f"{self._name} • {label}")
                    if caption:
                        caption_lbl.config(text=caption)
                    elif state == "IDLE":
                        caption_lbl.config(text="Say 'Hey Victor' or click here")
                    root.update_idletasks()
                    cur_w = max(220, root.winfo_reqwidth())
                    cur_h = root.winfo_reqheight()
                    root.geometry(f"{cur_w}x{cur_h}+{root.winfo_x()}+{root.winfo_y()}")
                root.after(50, _poll)

            self._ready.set()
            root.after(50, _poll)
            root.mainloop()
        except Exception:
            self._ready.set()
