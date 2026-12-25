"""What the window wants to know about a queued NZB before it starts.

Only its size for now. An NZB of a large release weighs tens of megabytes,
so the size is worked out once, off the interface thread, and the window is
told when it is there. No Tk here.
"""
from __future__ import annotations

import re
import threading
from typing import Callable, Dict, Optional

_SEGMENT = re.compile(rb"<segment\b[^>]*?\bbytes\s*=\s*[\"'](\d+)[\"']", re.IGNORECASE)
_BLOCK = 4 * 1024 * 1024


def nzb_total_bytes(path) -> int:
    """Sum of the segment sizes an NZB lists (0 when it cannot be read).

    A plain scan, not an XML parse: ten times faster, and a broken file gives
    whatever could be read instead of an error."""
    if not path:
        return 0
    total = 0
    try:
        with open(path, "rb") as fh:
            tail = b""
            while True:
                block = fh.read(_BLOCK)
                if not block:
                    break
                data = tail + block
                cut = data.rfind(b"<segment")          # a tag split between two blocks waits for the next
                if cut < 0 or data.find(b">", cut) >= 0:
                    cut = len(data)
                for m in _SEGMENT.finditer(data, 0, cut):
                    total += int(m.group(1))
                tail = data[cut:]
            for m in _SEGMENT.finditer(tail):
                total += int(m.group(1))
    except (OSError, ValueError):
        return 0
    return total


class SizeCache:
    """``get(path)`` answers at once: the size when it is known, else 0 while
    it is being worked out in the background (once per path)."""

    def __init__(self, compute: Callable[[object], int] = nzb_total_bytes,
                 on_ready: Optional[Callable[[], None]] = None):
        self._compute = compute
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._sizes: Dict[str, int] = {}
        self._pending = set()

    def get(self, path) -> int:
        key = str(path or "")
        if not key:
            return 0
        with self._lock:
            if key in self._sizes:
                return self._sizes[key]
            if key in self._pending:
                return 0
            self._pending.add(key)
        threading.Thread(target=self._work, args=(key,), name="DLER-NzbSize", daemon=True).start()
        return 0

    def _work(self, key: str) -> None:
        try:
            size = max(0, int(self._compute(key)))
        except Exception:
            size = 0
        with self._lock:
            self._sizes[key] = size                    # one integer per NZB ever queued: never evicted
            self._pending.discard(key)                 # (evicting made a long queue recompute for ever)
        if size > 0 and self._on_ready is not None:
            try:
                self._on_ready()
            except Exception:
                pass
