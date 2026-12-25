"""Extract a split 7z set WHILE it downloads.

The file table can span both final volumes. Fetch them and 001 first.
Measure the last two pieces independently and use the length of 001 for
the preceding pieces. Check that assumption when opening each one. The
DLL can therefore inspect the table while the middle pieces are in flight.

A failed size or CRC check, a damaged volume or a stop request ends the
reader and cleans up its own outputs before repair or ordinary extraction.

Same interface as ``OverlappedUnrar``: ``file_done`` for every completed file,
``start_if_ready`` as they arrive, ``finish`` when the download is over.
"""
from __future__ import annotations

from bisect import bisect_right

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from . import sevenzip_dll
from .sevenzip_dll import SevenZipDllExtractor, SourceAborted
from .unrar_extract import UnrarResult

logger = logging.getLogger(__name__)

_MAGIC = b"7z\xbc\xaf\x27\x1c"
_VOLUME = re.compile(r"^(.+\.7z)\.(\d{3,})$", re.IGNORECASE)
# Files that may sit next to the set without needing any processing.
_COMPANIONS = (".par2", ".nfo", ".sfv", ".srr", ".srs", ".txt", ".diz", ".nzb", ".url",
               ".jpg", ".jpeg", ".png")
MIN_VOLUMES = 3


def _base_name(name: str) -> str:
    return str(name).replace("\\", "/").rsplit("/", 1)[-1]


def volume_plan(names: Iterable[str]) -> Optional[List[str]]:
    """The volumes of the release's ONE split 7z set, in order (001 first),
    when extraction may follow the download; None otherwise.

    As for RAR sets, a success of the overlapped extraction ends the
    processing of the release, so every file must be accounted for: a volume
    of that set, a PAR2 file, or a companion that needs nothing. The volumes
    must be numbered 001..N without a gap, and there must be enough of them
    for the order of download to matter."""
    try:
        found: Dict[int, str] = {}
        base = None
        for raw in names or ():
            name = _base_name(raw)
            m = _VOLUME.match(name)
            if m:
                if base is None:
                    base = m.group(1).lower()
                elif m.group(1).lower() != base:
                    return None                       # a second set
                number = int(m.group(2))
                if number in found:
                    return None
                found[number] = name
            elif not name.lower().endswith(_COMPANIONS):
                return None
        n = len(found)
        if n < MIN_VOLUMES or sorted(found) != list(range(1, n + 1)):
            return None
        return [found[i] for i in range(1, n + 1)]
    except Exception:
        return None


def download_first(volumes: List[str]) -> List[str]:
    """The files the engine must fetch before the rest: the last volume (the
    file table), the one before it (in case the table straddles both), then
    volume 001 (the archive's start header). The rest follows in NZB order."""
    if len(volumes) < MIN_VOLUMES:
        return []
    return [volumes[-1], volumes[-2], volumes[0]]


class _VolumeSource:
    """The whole set as one byte stream whose reads wait for the volumes."""

    def __init__(self, owner: "Overlapped7z", volume_size: int, penultimate: int, last_size: int):
        self._owner = owner
        self._n = len(owner.volumes)
        # Only the regular prefix can use a fixed stride. The table may
        # straddle the last two pieces and either piece can be short.
        prefix = (self._n - 2) * volume_size
        self._offsets = [i * volume_size for i in range(self._n - 1)]
        self._offsets.extend((prefix + penultimate, prefix + penultimate + last_size))
        self.size = self._offsets[-1]
        self._handles: Dict[int, object] = {}

    def read_at(self, pos: int, n: int) -> bytes:
        if pos >= self.size or n <= 0:
            return b""
        idx = bisect_right(self._offsets, pos) - 1
        offset = pos - self._offsets[idx]
        want = self._offsets[idx + 1] - self._offsets[idx]
        f = self._handles.get(idx)
        if f is None:
            path = self._owner._wait_for(idx)          # blocks; raises SourceAborted
            real = os.path.getsize(path)
            if real != want:
                raise SourceAborted(f"{path.name} is {real} bytes, the set expects {want}")
            f = self._handles[idx] = open(path, "rb", buffering=0)
            for old in [k for k in self._handles if k < idx - 1 and k != self._n - 1]:
                self._handles.pop(old).close()         # sequential reader: keep a small window
        f.seek(offset)
        return f.read(min(n, want - offset))

    def close(self) -> None:
        for f in self._handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._handles.clear()


class Overlapped7z:
    """Feed it completed files (``file_done``), call ``start_if_ready`` as they
    arrive, and ``finish`` when the download is over.

    volumes : the set's volume names in order (see ``volume_plan``).
    dll_path : 7z.dll.
    Remaining keyword arguments are passed to ``SevenZipDllExtractor``.
    """
    # The flux-tendu drain (stored RAR sets) has first refusal on RAR releases;
    # it has nothing to say about a 7z set.
    independent_of_drain = True

    def __init__(self, extract_dir, dll_path, volumes: List[str], password: Optional[str] = None,
                 **extractor_kwargs):
        self.extract_dir = Path(extract_dir)
        self.dll_path = str(dll_path)
        self.volumes = [_base_name(v) for v in volumes]
        self.password = password
        self._kwargs = extractor_kwargs
        self._index = {v.lower(): i for i, v in enumerate(self.volumes)}
        self._cond = threading.Condition()
        self._done: Dict[int, Path] = {}             # volume index -> final path
        self._download_finished = False
        self._abort = False
        self._thread: Optional[threading.Thread] = None
        self._result: Optional[UnrarResult] = None
        self._extractor: Optional[SevenZipDllExtractor] = None
        self.started = False
        self.started_at = 0.0
        self.eligible = len(self.volumes) >= MIN_VOLUMES and sevenzip_dll.available(dll_path)
        self.decline_reason = "" if self.eligible else "7z.dll not available, or not a split set"
        self.download_first = download_first(self.volumes) if self.eligible else []

    # ------------------------------------------------------------------
    # Inputs (thread-safe)
    # ------------------------------------------------------------------
    def file_done(self, idx: int, path) -> None:
        """A downloaded file is complete, closed and at its final path."""
        p = Path(path)
        vol = self._index.get(p.name.lower())
        if vol is None:
            return
        with self._cond:
            self._done[vol] = p
            self._cond.notify_all()

    def start_if_ready(self) -> bool:
        """Start once volume 001 and both final volumes are complete: together
        they give the archive's start header, its file table and the geometry
        of the set. Returns True when the extraction is running (or has run)."""
        with self._cond:
            if self.started:
                return True
            if self._abort or not self.eligible:
                return False
            first, last = self._done.get(0), self._done.get(len(self.volumes) - 1)
            if first is None or last is None:
                return False
            try:
                with open(first, "rb") as fh:
                    magic = fh.read(6)
                v, tail = first.stat().st_size, last.stat().st_size
            except OSError:
                return False                         # transient: try again later
            if magic != _MAGIC:
                self.eligible = False
                self.decline_reason = f"{first.name} is not a 7z archive"
                return False
            previous = self._done.get(len(self.volumes) - 2)
            if previous is None:
                return False
            try:
                penultimate = previous.stat().st_size
            except OSError:
                return False
            if min(v, penultimate, tail) <= 0:
                self.eligible = False
                self.decline_reason = "empty split volume"
                return False
            self.started = True
            self.started_at = time.monotonic()
        logger.info("[7Z-OVERLAP] first and last volumes complete (%d volumes of %d MB): "
                    "extracting during download -> %s", len(self.volumes), v // (1024 * 1024),
                    self.extract_dir)
        self._thread = threading.Thread(target=self._run, args=(v, penultimate, tail),
                                        name="DLER-7zOverlap", daemon=True)
        self._thread.start()
        return True

    # ------------------------------------------------------------------
    # Extraction thread
    # ------------------------------------------------------------------
    def _wait_for(self, vol: int) -> Path:
        """Block until volume ``vol`` is complete. Raises SourceAborted when it
        never will be."""
        with self._cond:
            while True:
                if self._abort:
                    raise SourceAborted("stopped")
                p = self._done.get(vol)
                if p is not None:
                    return p
                if self._download_finished:
                    raise SourceAborted(f"volume never completed: {self.volumes[vol]}")
                self._cond.wait(0.25)

    @property
    def unpacked_seen(self) -> int:
        """Bytes the archive holds once unpacked (exact as soon as its table
        has been read; 0 before)."""
        ex = self._extractor
        return int(getattr(ex, "unpacked_total", 0) or 0)

    def _run(self, volume_size: int, penultimate: int, last_size: int) -> None:
        source = _VolumeSource(self, volume_size, penultimate, last_size)
        try:
            ex = self._extractor = SevenZipDllExtractor(
                self.dll_path, source, self.extract_dir, password=self.password,
                stop_flag=lambda: self._abort, protect_existing=True, **self._kwargs)
            res = ex.run()
        except Exception as e:
            logger.exception("[7Z-OVERLAP] crashed")
            res = UnrarResult(False, reason=f"unexpected error: {e}")
        finally:
            source.close()
        with self._cond:
            self._result = res
            self._cond.notify_all()
        logger.info("[7Z-OVERLAP] done: ok=%s files=%d %s", res.ok, len(res.files), res.reason)

    # ------------------------------------------------------------------
    # End of download
    # ------------------------------------------------------------------
    def finish(self, download_ok: bool,
               should_stop: Optional[Callable[[], bool]] = None) -> UnrarResult:
        """The download is over: let the extraction complete and return its
        result. A volume not reported by now never will be, so the reads stop
        waiting for it. ``should_stop`` True aborts."""
        if not download_ok or self._abort:
            self.abort()
            return UnrarResult(False, reason="download failed or volume never completed", cancelled=True)
        with self._cond:
            self._download_finished = True
            self._cond.notify_all()
        t = self._thread
        if not self.started or t is None:
            return UnrarResult(False, reason=self.decline_reason or "not started")
        while t.is_alive():
            t.join(timeout=0.1)
            if t.is_alive() and should_stop is not None and should_stop():
                self.abort()
                break
        with self._cond:
            res = self._result
        if res is None:
            return UnrarResult(False, reason="aborted", cancelled=True)
        return res

    def abort(self) -> None:
        """Stop the extraction (it removes what it wrote). Never raises."""
        with self._cond:
            self._abort = True
            self._cond.notify_all()
        t = self._thread
        if t is not None:
            t.join()  # no repair may race a live reader or its cleanup
