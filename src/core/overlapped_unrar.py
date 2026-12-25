"""Extract a RAR set WHILE it downloads (any RAR: compressed, multi-file,
password-protected) — the counterpart of the stored-only flux-tendu demuxer.

UnRAR walks a multi-volume set strictly in order and consults a callback before
using each next volume (``UnrarStreamExtractor.wait_for_volume``). During a
download the engine keeps every unfinished file open for writing, so UnRAR
cannot open such a volume (sharing violation) and asks instead; the gate here
simply blocks that call until the engine has reported the volume complete.
Extraction therefore runs as fast as volumes arrive, and is already most of a
download-time ahead when the download ends.

Scope and safety:

* Only sets with real volume names (``.partNN.rar`` / ``.rar`` + ``.rNN``) and
  exactly one first volume in the release. Anything else never starts, and the
  regular post-download extraction runs unchanged.
* Never deletes or modifies a downloaded volume.
* On any failure (CRC error because an article was damaged, wrong password, a
  volume that never arrives, STOP) the extractor removes everything it wrote,
  so the regular path (PAR2 repair, then extraction) starts from a clean
  destination.
* A success means every extracted file passed UnRAR's own checksum.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Union

from .ram_rar import rar_volume_index_from_filename
from .unrar_extract import UnrarResult, UnrarStreamExtractor, unrar_available

logger = logging.getLogger(__name__)

_RAR_MAGIC = b"Rar!\x1a\x07"


def count_first_volumes(names: Iterable[str]) -> int:
    """How many RAR sets a list of file names holds (number of first volumes)."""
    return sum(1 for n in names if rar_volume_index_from_filename(str(n)) == 0)


# Files that may sit next to the one RAR set without needing any processing.
_COMPANIONS = (".par2", ".nfo", ".sfv", ".srr", ".srs", ".txt", ".diz", ".nzb", ".url", ".jpg", ".jpeg", ".png")
_NEW_VOLUME = re.compile(r"^(.*)\.part\d+\.rar$")
_OLD_VOLUME = re.compile(r"^(.*)\.(?:rar|[r-z]\d{2,})$")


def is_companion(name: str) -> bool:
    return name.lower().endswith(_COMPANIONS)


def _volume_base(name: str):
    """Base name of a RAR volume ("x" for x.part03.rar, x.rar, x.r07); None for anything else."""
    low = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    m = _NEW_VOLUME.match(low) or _OLD_VOLUME.match(low)
    return m.group(1) if m else None


def names_allow_overlap(names) -> bool:
    """True when extraction may follow the download: the release is exactly
    ONE RAR set with real volume names (``x.part01.rar`` ..., or ``x.rar`` +
    ``x.r00`` ...) and nothing else that would need work afterwards.

    A success of the overlapped extraction ends the processing of the
    release, so every file must be accounted for: a volume of that set, a
    PAR2 file, or a companion that needs nothing (.nfo, .sfv ...). Another
    archive, a second set, a name without a known extension (obfuscated): the
    regular path decides, after the download."""
    try:
        names = [str(n) for n in (names or ())]
        if count_first_volumes(names) != 1:
            return False
        first = next(n for n in names if rar_volume_index_from_filename(n) == 0)
        base = _volume_base(first)
        if base is None:
            return False
        for n in names:
            low = n.lower()
            if _volume_base(n) == base or is_companion(low):
                continue
            return False
        return True
    except Exception:
        return False


def rar_volume_plan(names) -> Dict[int, int]:
    """Global NZB index -> dense RAR ordinal, only for one unambiguous set."""
    names = list(names or ())
    if not names_allow_overlap(names):
        return {}
    order = {}
    schemes = set()
    for idx, name in enumerate(names):
        base = str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()
        if _volume_base(base) is None:
            continue
        modern = _NEW_VOLUME.match(base) is not None
        schemes.add(modern)
        if modern and re.search(r"\.part0+\.rar$", base):
            return {}
        number = rar_volume_index_from_filename(base)
        if number is None:
            return {}
        order[idx] = number
    if len(schemes) != 1 or sorted(order.values()) != list(range(len(order))):
        return {}
    return order


class OverlappedUnrar:
    """Feed it completed files (``file_done``), call ``start_if_ready`` as they
    arrive, and ``finish`` when the download is over.

    Parameters
    ----------
    expected_names : iterable of str, optional
        File names listed by the NZB. When given, the extractor only ever
        starts if they contain exactly ONE first RAR volume.
    Remaining keyword arguments are passed to ``UnrarStreamExtractor``.
    """

    def __init__(self, extract_dir, password: Optional[str] = None,
                 expected_names: Optional[Iterable[str]] = None, **extractor_kwargs):
        self.extract_dir = Path(extract_dir)
        self.password = password
        self._kwargs = extractor_kwargs
        self._cond = threading.Condition()
        self._done: Dict[str, Path] = {}          # lower-cased file name -> final path
        self._first = None
        self._download_finished = False
        self._abort = False
        self._thread: Optional[threading.Thread] = None
        self._result: Optional[UnrarResult] = None
        self._extractor: Optional[UnrarStreamExtractor] = None
        self.started = False
        self.started_at = 0.0
        self.eligible = unrar_available()
        self.decline_reason = "" if self.eligible else "UnRAR DLL not available"
        if self.eligible and expected_names is not None:
            n = count_first_volumes(expected_names)
            if n != 1:
                self.eligible = False
                self.decline_reason = (f"{n} RAR sets with recognisable names in the release "
                                       f"(needs exactly 1)")

    # ------------------------------------------------------------------
    # Inputs (thread-safe)
    # ------------------------------------------------------------------
    def file_done(self, idx: int, path) -> None:
        """A downloaded file is complete, closed and at its final path."""
        p = Path(path)
        with self._cond:
            if rar_volume_index_from_filename(p.name.lower()) == 0:
                if self._first is not None and p.name.lower() != self._first.name.lower():
                    self.eligible = False
                    self.decline_reason = "several first volumes seen"
                self._first = p
            self._done[p.name.lower()] = p
            self._cond.notify_all()

    def _first_volume(self) -> Optional[Path]:
        first = self._first
        if first is None:
            return None
        try:
            with open(first, "rb") as fh:
                if fh.read(6) != _RAR_MAGIC:
                    self.eligible = False
                    self.decline_reason = f"{first.name} is not a RAR archive"
                    return None
        except OSError:
            return None                              # transient: try again later
        return first

    def start_if_ready(self) -> bool:
        """Start extracting once the first volume is complete. Returns True
        when the extraction is running (or has run)."""
        with self._cond:
            if self.started:
                return True
            if self._abort or not self.eligible:
                return False
            first = self._first_volume()
            if first is None:
                return False
            self.started = True
            self.started_at = time.monotonic()
        logger.info("[UNRAR-OVERLAP] first volume complete (%s): extracting during download -> %s",
                    first.name, self.extract_dir)
        self._thread = threading.Thread(target=self._run, args=(first,),
                                        name="DLER-UnrarOverlap", daemon=True)
        self._thread.start()
        return True

    # ------------------------------------------------------------------
    # Extraction thread
    # ------------------------------------------------------------------
    def _gate(self, path: str, found: bool) -> Union[bool, str]:
        """Called by UnRAR before each next volume: block until the engine has
        reported it complete. ``found`` False = UnRAR could not open it (still
        held open by the downloader, or not where expected)."""
        name = Path(path).name.lower()
        with self._cond:
            while True:
                if self._abort:
                    return False
                final = self._done.get(name)
                if final is not None:
                    break
                if self._download_finished:
                    logger.info("[UNRAR-OVERLAP] volume never completed: %s", Path(path).name)
                    return False
                self._cond.wait(0.25)
        if found:
            return True
        if os.path.normcase(str(final)) != os.path.normcase(path):
            return str(final)                        # completed elsewhere: redirect
        return True                                  # now closed by the downloader: retry

    @property
    def unpacked_seen(self) -> int:
        """Bytes the archive has announced so far (see UnrarStreamExtractor)."""
        ex = self._extractor
        return int(getattr(ex, "unpacked_seen", 0) or 0)

    def _run(self, first: Path) -> None:
        try:
            ex = self._extractor = UnrarStreamExtractor(
                first, self.extract_dir, password=self.password,
                wait_for_volume=self._gate, stop_flag=lambda: self._abort, protect_existing=True,
                **self._kwargs)
            res = ex.run()
        except Exception as e:
            logger.exception("[UNRAR-OVERLAP] crashed")
            res = UnrarResult(False, reason=f"unexpected error: {e}")
        with self._cond:
            self._result = res
            self._cond.notify_all()
        logger.info("[UNRAR-OVERLAP] done: ok=%s files=%d %s",
                    res.ok, len(res.files), res.reason)

    # ------------------------------------------------------------------
    # End of download
    # ------------------------------------------------------------------
    def finish(self, download_ok: bool,
               should_stop: Optional[Callable[[], bool]] = None) -> UnrarResult:
        """The download is over: let the extraction complete (it may still have
        a while to go on a slow destination) and return its result. A volume
        that has not been reported by now never will be, so the gate stops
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
