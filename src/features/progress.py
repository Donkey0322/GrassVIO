"""Terminal progress bar.

The TTY layout follows jobradar ``renderProgress``: a 30-cell bar, ``current/total``,
a percentage, and elapsed / ETA. The bar updates as soon as the count changes.
Elapsed and ETA change once per wall-clock second, including while a step is
still running. Without a TTY, each update is one log line.
"""

from __future__ import annotations

import math
import sys
import threading
from typing import TextIO


def format_duration(ms: float) -> str:
    """``90000`` -> ``1m30s``. Non-finite or negative values render as ``--``."""
    if not math.isfinite(ms) or ms < 0:
        return "--"
    total_seconds = int(ms // 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    if hours > 0:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m{seconds:02d}s"
    return f"{total_seconds}s"


def format_bar(
    current: int,
    total: int,
    elapsed_ms: float,
    eta_ms: float,
    label: str = "",
    width: int = 30,
) -> str:
    """One progress line, without the carriage return."""
    ratio = current / total if total > 0 else 0.0
    filled = round(width * ratio)
    filled = min(width, max(0, filled))
    bar = "█" * filled + "-" * (width - filled)
    percent = f"{ratio * 100:.1f}"
    timing = format_duration(elapsed_ms)
    if current < total:
        timing = f"{timing} ETA {format_duration(eta_ms)}"
    suffix = f"  {label}" if label else ""
    return f"[{bar}] {current}/{total} ({percent}%) {timing}{suffix}"


class Progress:
    """A single progress run. ``update`` moves the count; a thread refreshes the clock."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream: TextIO = sys.stderr if stream is None else stream
        isatty = getattr(self._stream, "isatty", None)
        self._tty = bool(isatty()) if callable(isatty) else False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._current = 0
        self._total = 0
        self._label = ""
        self._displayed_elapsed_ms = 0.0
        self._displayed_eta_ms = math.nan

    def start(self, total: int) -> None:
        """Start (or restart) a run at 0/``total`` so the clock ticks immediately."""
        self.close()
        self._stop = threading.Event()
        with self._lock:
            self._started_at = _now_ms()
            self._current = 0
            self._total = total
            self._label = ""
            self._displayed_elapsed_ms = 0.0
            self._displayed_eta_ms = math.nan
        self._draw(refresh_timing=True)
        self._ensure_thread()

    def update(self, current: int, label: str = "") -> None:
        """Advance the count. Passing a smaller count restarts the clock."""
        restart = False
        with self._lock:
            if self._started_at is None or current < self._current:
                self._started_at = _now_ms()
                self._displayed_elapsed_ms = 0.0
                self._displayed_eta_ms = math.nan
                restart = True
            self._current = current
            if label:
                self._label = label
            done = self._total > 0 and current >= self._total
        if restart:
            self._ensure_thread()
        self._draw(refresh_timing=done)
        if done:
            if self._tty:
                self._stream.write("\n")
                self._stream.flush()
            self.close()

    def close(self) -> None:
        """Stop the clock thread. Safe to call more than once."""
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _ensure_thread(self) -> None:
        if not self._tty or self._thread is not None:
            return
        thread = threading.Thread(target=self._tick, name="progress", daemon=True)
        self._thread = thread
        thread.start()

    def _tick(self) -> None:
        while not self._stop.wait(1.0):
            self._draw(refresh_timing=True)

    def _draw(self, refresh_timing: bool) -> None:
        with self._lock:
            if self._started_at is None or self._total <= 0:
                return
            if refresh_timing:
                self._displayed_elapsed_ms = _now_ms() - self._started_at
                if 0 < self._current < self._total and self._displayed_elapsed_ms > 0:
                    remaining = self._total - self._current
                    self._displayed_eta_ms = remaining * self._displayed_elapsed_ms / self._current
                else:
                    self._displayed_eta_ms = math.nan
            line = format_bar(
                self._current,
                self._total,
                self._displayed_elapsed_ms,
                self._displayed_eta_ms,
                self._label,
            )
            tty = self._tty
        if tty:
            self._stream.write(f"\r{line}\033[K")
            self._stream.flush()
            return
        self._stream.write(line + "\n")
        self._stream.flush()


def _now_ms() -> float:
    import time

    return time.monotonic() * 1000.0
