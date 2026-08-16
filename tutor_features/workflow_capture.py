"""
Workflow capture — record a sequence of clicks + keystrokes the user
performs, then let Clicky explain or replay them.

Status: foundation laid. Hotkey + recording loop work. Replay layer is
intentionally a stub — playback of synthetic input is a security concern
and needs a careful UX (preview, confirm, undo) before it's safe to ship.

Use:
    capt = WorkflowCapture()
    capt.start()      # Ctrl+Alt+R → starts capture
    # ... user clicks around, types
    capt.stop()       # Ctrl+Alt+R again → stops, returns events list

Each event:  {"t": float, "kind": "click"|"key", "data": {...}}

Typed characters are never stored verbatim — the summary is handed to a cloud
LLM, so printable keys are counted instead of recorded and capture pauses while
a sensitive window (password manager, login form) is in the foreground.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from tutor import active_window_title, is_sensitive_window

# Keys recorded by name — navigation/shortcut keys carry no typed content.
_SAFE_KEY_NAMES = {
    "enter", "tab", "esc", "space", "backspace", "delete", "up", "down",
    "left", "right", "home", "end", "page_up", "page_down", "ctrl", "ctrl_l",
    "ctrl_r", "alt", "alt_l", "alt_r", "alt_gr", "shift", "shift_l", "shift_r",
    "cmd", "cmd_l", "cmd_r", "caps_lock", "insert", "print_screen", "pause",
    "num_lock", "scroll_lock", "menu",
} | {f"f{i}" for i in range(1, 25)}


def _describe_key(key) -> Optional[str]:
    """Name of a non-printable key, or None when the key carries typed content."""
    name = getattr(key, "name", None)
    if name and name.lower() in _SAFE_KEY_NAMES:
        return name.lower()
    return None


class WorkflowCapture:
    def __init__(self):
        self._events: list[dict] = []
        self._t0: float = 0.0
        self._is_running = False
        self._listener_kb = None
        self._listener_mouse = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    @staticmethod
    def _paused() -> bool:
        """True while a sensitive window is focused — nothing is recorded then."""
        return is_sensitive_window(active_window_title())

    def start(self) -> bool:
        try:
            from pynput import mouse, keyboard   # type: ignore
        except ImportError:
            return False
        self._events = []
        self._t0 = time.monotonic()
        self._is_running = True

        def on_click(x, y, button, pressed):
            if pressed and self._is_running and not self._paused():
                self._events.append({
                    "t": time.monotonic() - self._t0,
                    "kind": "click",
                    "data": {"x": x, "y": y, "button": str(button)},
                })

        def on_press(key):
            if not self._is_running or self._paused():
                return
            name = _describe_key(key)
            if name is not None:
                self._events.append({
                    "t": time.monotonic() - self._t0,
                    "kind": "key",
                    "data": {"key": name},
                })
                return
            # Printable key — count it instead of storing what was typed.
            last = self._events[-1] if self._events else None
            if last is not None and last["kind"] == "typing":
                last["data"]["chars"] += 1
            else:
                self._events.append({
                    "t": time.monotonic() - self._t0,
                    "kind": "typing",
                    "data": {"chars": 1},
                })

        self._listener_mouse = mouse.Listener(on_click=on_click)
        self._listener_kb    = keyboard.Listener(on_press=on_press)
        self._listener_mouse.start()
        self._listener_kb.start()
        return True

    def stop(self) -> list[dict]:
        if not self._is_running:
            return []
        self._is_running = False
        for li in (self._listener_mouse, self._listener_kb):
            try:
                if li:
                    li.stop()
            except Exception:
                pass
        return list(self._events)

    def summarise(self) -> str:
        """Plain-English summary the LLM can ingest."""
        if not self._events:
            return "(no actions recorded)"
        lines = []
        for e in self._events[:40]:
            t = e["t"]
            if e["kind"] == "click":
                d = e["data"]
                lines.append(f"  [{t:5.1f}s] click {d['button']} at ({d['x']}, {d['y']})")
            elif e["kind"] == "typing":
                n = e["data"]["chars"]
                lines.append(f"  [{t:5.1f}s] typed {n} character{'s' if n != 1 else ''}")
            else:
                lines.append(f"  [{t:5.1f}s] key {e['data']['key']}")
        if len(self._events) > 40:
            lines.append(f"  …and {len(self._events) - 40} more events.")
        return "Recorded workflow:\n" + "\n".join(lines)
