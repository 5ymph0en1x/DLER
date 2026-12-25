"""Relocate direct ("no archive") downloads to their final disk WHILE downloading.

The engine downloads to a fast scratch disk (random writes at wire speed); the
final destination is typically a slower disk that is only fast for large
sequential writes. Until now the scratch -> destination copy only STARTED once
the whole download had finished, so the two durations simply added up.

``StreamRelocator`` follows the download instead: the engine announces each
file and how many of its leading bytes are final ("contiguous watermark"); the
relocator copies exactly those bytes, file after file in NZB order, through the
unbuffered ``OverlappedWriter``. When the download ends, the copy is already
most of a download-time ahead.

Safety contract:

* Only bytes below the announced watermark are ever read. They are final: the
  engine wrote them, and a rejected (bad CRC) or missing article leaves a gap
  that stops the watermark.
* A scratch source is deleted only after its copy is complete and the sizes
  match.
* ``finish(clean=False)`` — the transfer was not proven intact — and
  ``abort()`` remove everything written to the destination and keep every
  source, so the regular path (PAR2 on the scratch disk, then relocate) runs
  from an untouched state.

It is a passive state machine (like DrainController): ``file_*`` /
``handle_event`` are thread-safe inputs, ``pump()`` does one unit of copying on
the caller's thread.
"""
from __future__ import annotations

import ctypes
import logging
import msvcrt
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .unbuffered_writer import OverlappedWriter

logger = logging.getLogger(__name__)

_GENERIC_READ = 0x80000000
_FILE_SHARE_ALL = 0x1 | 0x2 | 0x4          # read | write | delete
_OPEN_EXISTING = 3
_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.restype = wintypes.HANDLE
_k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]


def open_shared_for_read(path):
    """Open ``path`` for reading while another process keeps writing to it and
    may RENAME it (FILE_SHARE_DELETE — Python's own ``open`` does not grant it,
    so the engine's rename-at-completion would fail with a sharing violation).
    Returns an unbuffered binary file object."""
    handle = _k32.CreateFileW(str(path), _GENERIC_READ, _FILE_SHARE_ALL, None,
                              _OPEN_EXISTING, _FILE_FLAG_SEQUENTIAL_SCAN, None)
    if not handle or handle == wintypes.HANDLE(-1).value:
        raise OSError(ctypes.get_last_error(), f"cannot open {path}")
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    return open(fd, "rb", buffering=0)


def default_skip(name: str) -> bool:
    """Recovery files stay on the scratch disk (see module docstring). A file
    still downloading may carry the engine's temporary ".dlerpart" suffix."""
    low = name.lower()
    if low.endswith(".dlerpart"):
        low = low[:-len(".dlerpart")]
    return low.endswith(".par2")


@dataclass
class RelocateResult:
    ok: bool
    files: List[Path] = field(default_factory=list)
    bytes_relocated: int = 0
    reason: str = ""
    seconds: float = 0.0


class _File:
    __slots__ = ("idx", "src", "alloc", "watermark", "done", "final_src", "copied",
                 "reader", "writer", "dest", "finished", "skipped")

    def __init__(self, idx: int, src: Path, alloc: int, skipped: bool):
        self.idx = idx
        self.src = src
        self.alloc = alloc
        self.watermark = 0
        self.done = False
        self.final_src: Optional[Path] = None
        self.copied = 0
        self.reader = None
        self.writer: Optional[OverlappedWriter] = None
        self.dest: Optional[Path] = None
        self.finished = False
        self.skipped = skipped


class StreamRelocator:
    def __init__(self, dest_dir, skip: Callable[[str], bool] = default_skip,
                 block: int = 64 * 1024 * 1024,
                 on_progress: Optional[Callable[[int], None]] = None):
        self.dest_dir = Path(dest_dir)
        self._skip = skip
        self._block = block
        self._on_progress = on_progress
        self._lock = threading.Lock()
        self._files: Dict[int, _File] = {}
        self._order: List[int] = []
        self._cursor = 0
        self.bytes_copied = 0
        self.aborted = False
        self.reason = ""
        self._created_dest_dir = False
        self._started_at: Optional[float] = None

    # ------------------------------------------------------------------
    # Inputs (thread-safe; called from engine threads or the event pump)
    # ------------------------------------------------------------------
    def file_prepared(self, idx: int, path, alloc_size: int) -> None:
        path = Path(path)
        with self._lock:
            if idx in self._files:
                return
            self._files[idx] = _File(idx, path, int(alloc_size), self._skip(path.name))
            self._order = sorted(self._files)

    def file_progress(self, idx: int, contiguous: int) -> None:
        with self._lock:
            f = self._files.get(idx)
            if f is not None and contiguous > f.watermark:
                f.watermark = int(contiguous)

    def file_done(self, idx: int, final_path) -> None:
        with self._lock:
            f = self._files.get(idx)
            if f is not None:
                f.final_src = Path(final_path)
                f.done = True

    def handle_event(self, event) -> None:
        """Apply one worker-channel event: ("prep", idx, path, size),
        ("wm", idx, contiguous) or ("done", idx, final_path)."""
        try:
            kind = event[0]
            if kind == "prep":
                self.file_prepared(event[1], event[2], event[3])
            elif kind == "wm":
                self.file_progress(event[1], event[2])
            elif kind == "done":
                self.file_done(event[1], event[2])
        except Exception as e:
            logger.debug("[RELOC] bad event %r: %s", event, e)

    # ------------------------------------------------------------------
    # Copying
    # ------------------------------------------------------------------
    def _current(self) -> Optional[_File]:
        with self._lock:
            while self._cursor < len(self._order):
                f = self._files[self._order[self._cursor]]
                if f.finished or f.skipped:
                    self._cursor += 1
                    continue
                return f
        return None

    def _open(self, f: _File) -> None:
        src = f.final_src if (f.done and f.final_src is not None) else f.src
        if not self.dest_dir.exists():
            self.dest_dir.mkdir(parents=True, exist_ok=True)
            self._created_dest_dir = True
        f.reader = open_shared_for_read(src)
        f.dest = self.dest_dir / src.name
        f.writer = OverlappedWriter(f.dest, block=self._block, expected_size=f.alloc)
        if self._started_at is None:
            self._started_at = time.monotonic()

    def _complete(self, f: _File) -> None:
        """Close the finished copy and give the file its final name."""
        f.reader.close()
        f.reader = None
        f.writer.close()
        f.writer = None
        final_name = (f.final_src or f.src).name
        if f.dest.name != final_name:
            target = self.dest_dir / final_name
            os.replace(f.dest, target)
            f.dest = target
        f.finished = True

    def pump(self) -> bool:
        """Copy the next available piece (at most one block). Returns True when
        it made progress, False when there is nothing to do right now."""
        if self.aborted:
            return False
        f = self._current()
        if f is None:
            return False
        try:
            with self._lock:
                done, watermark, final_src = f.done, f.watermark, f.final_src
            if done:
                limit = os.path.getsize(final_src if final_src is not None else f.src)
            else:
                limit = watermark
            avail = limit - f.copied
            if avail <= 0:
                if not done:
                    return False                      # wait for the engine
                if f.writer is None:
                    self._open(f)                     # empty (or already fully read) file
                self._complete(f)
                return True
            if f.writer is None:
                self._open(f)
            n = f.writer.fill_from(f.reader, avail)
            if not n:
                if done:
                    raise OSError(f"{f.src.name}: source is shorter than expected "
                                  f"({f.copied} of {limit} bytes)")
                return False
            f.copied += n
            self.bytes_copied += n
            if self._on_progress is not None:
                try:
                    self._on_progress(self.bytes_copied)
                except Exception:
                    pass
            if done and f.copied >= limit:
                self._complete(f)
            return True
        except Exception as e:
            self.abort(f"relocation error: {e}")
            return False

    # ------------------------------------------------------------------
    # End of download
    # ------------------------------------------------------------------
    def finish(self, clean: bool,
               should_stop: Optional[Callable[[], bool]] = None) -> RelocateResult:
        """Call once the download is over and every event has been applied.

        ``clean`` must be True only when the download succeeded AND was proven
        intact; otherwise the copy is discarded (PAR2 has to run on the scratch
        disk first). On success every relocated source has been deleted.
        ``should_stop`` is polled between blocks while catching up (a slow
        destination can still be minutes behind): True aborts."""
        if self.aborted:
            return RelocateResult(False, reason=self.reason or "aborted")
        if not clean:
            self.abort("download not proven clean")
            return RelocateResult(False, reason=self.reason)

        while True:
            if should_stop is not None and should_stop():
                self.abort("stopped by user")
                break
            if not self.pump():
                break
        if self.aborted:
            return RelocateResult(False, reason=self.reason)

        with self._lock:
            payload = [self._files[i] for i in self._order if not self._files[i].skipped]
        unfinished = [f.src.name for f in payload if not f.finished]
        if unfinished:
            self.abort(f"incomplete: {unfinished[:3]}")
            return RelocateResult(False, reason=self.reason)

        # Every copy is complete: verify sizes, then (and only then) drop sources.
        for f in payload:
            src = f.final_src or f.src
            try:
                if os.path.getsize(f.dest) != os.path.getsize(src):
                    self.abort(f"size mismatch after copy: {src.name}")
                    return RelocateResult(False, reason=self.reason)
            except OSError as e:
                self.abort(f"cannot verify {src.name}: {e}")
                return RelocateResult(False, reason=self.reason)
        for f in payload:
            try:
                os.unlink(f.final_src or f.src)
            except OSError as e:
                logger.warning("[RELOC] could not delete scratch source %s: %s", f.src.name, e)

        seconds = (time.monotonic() - self._started_at) if self._started_at else 0.0
        return RelocateResult(True, files=[f.dest for f in payload],
                              bytes_relocated=self.bytes_copied, seconds=seconds)

    def abort(self, reason: str = "aborted") -> None:
        """Stop, remove everything written to the destination, keep all sources.
        Never raises; idempotent. Must be called from the pumping thread (or
        once it has stopped) — use ``RelocationDriver.abort`` otherwise."""
        if self.aborted:
            return
        self.aborted = True
        self.reason = reason
        logger.info("[RELOC] aborted: %s", reason)
        with self._lock:
            files = list(self._files.values())
        for f in files:
            try:
                if f.reader is not None:
                    f.reader.close()
            except Exception:
                pass
            f.reader = None
            if f.writer is not None:
                f.writer.abort()
                f.writer = None
            if f.dest is not None:
                try:
                    os.unlink(f.dest)
                except OSError:
                    pass
        if self._created_dest_dir:
            try:
                os.rmdir(self.dest_dir)
            except OSError:
                pass


class RelocationDriver:
    """Runs a StreamRelocator on its own thread for the duration of a download.

    ``channel`` is the worker -> parent event channel (multiprocess mode); with
    ``None`` the engine's callbacks are expected to feed the relocator directly
    (single-process mode). The thread only ever pumps; ``finish`` / ``abort``
    stop and join it first, so the relocator is never touched concurrently.
    """

    def __init__(self, relocator: StreamRelocator, channel=None):
        self.relocator = relocator
        self._channel = channel
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="DLER-Relocate", daemon=True)
        self._thread.start()

    def _apply_events(self, timeout: float) -> None:
        if self._channel is None:
            if timeout > 0:
                self._stop.wait(timeout)
            return
        for event in self._channel.poll_events(timeout):
            self.relocator.handle_event(event)

    def _run(self) -> None:
        busy = False
        while not self._stop.is_set():
            try:
                # Idle: sleep on the channel (wakes on news). Busy: just drain it.
                self._apply_events(0.0 if busy else 0.05)
                busy = self.relocator.pump()
            except Exception as e:          # never let the thread die silently
                logger.warning("[RELOC] driver error: %s", e)
                busy = False
                self._stop.wait(0.2)

    def _halt(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join()
            self._thread = None

    def finish(self, clean: bool, should_stop=None) -> RelocateResult:
        """Stop pumping, apply the last events, then complete (or discard) the
        relocation on the caller's thread. See StreamRelocator.finish."""
        self._halt()
        try:
            self._apply_events(0.0)
        except Exception as e:
            logger.debug("[RELOC] final event drain failed: %s", e)
        return self.relocator.finish(clean, should_stop=should_stop)

    def abort(self, reason: str = "aborted") -> None:
        self._halt()
        self.relocator.abort(reason)
