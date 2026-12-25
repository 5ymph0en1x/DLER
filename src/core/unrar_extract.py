"""RAR extraction through UnRAR64.dll, written by the unbuffered OverlappedWriter.

UnRAR can decode RAR5 volumes concurrently and asks before reading the
next volume. This lets extraction start while later volumes download.
The destination writer batches sequential I/O to avoid competing with
the working directory for cache space.

How: the archive is opened in extract mode and every file is processed with
``RAR_TEST``. In that mode the DLL decrypts / unpacks / CRC-checks the entry
and hands the plain data to the ``UCM_PROCESSDATA`` callback instead of writing
it; the callback copies it (``memmove``, no Python bytes) into the
OverlappedWriter's aligned blocks. A CRC or password error is reported by the
DLL's return code.

Safety contract (same as the flux-tendu demuxer): this never deletes or
modifies an input volume, and on ANY failure it removes everything it created
so the caller can fall back to the regular extractor from a clean destination.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Union

from .ram_rar import (
    UNRARCALLBACK,
    ERAR_SUCCESS, ERAR_END_ARCHIVE, ERAR_BAD_DATA, ERAR_MISSING_PASSWORD, ERAR_BAD_PASSWORD,
    ERAR_EOPEN, ERAR_BAD_ARCHIVE, ERAR_UNKNOWN_FORMAT,
    RAR_OM_EXTRACT, RAR_SKIP, RAR_TEST,
    UCM_CHANGEVOLUME, UCM_PROCESSDATA, UCM_NEEDPASSWORD, UCM_CHANGEVOLUMEW, UCM_NEEDPASSWORDW,
    RHDF_SPLITBEFORE, RHDF_ENCRYPTED, RHDF_DIRECTORY,
)
from .unbuffered_writer import OverlappedWriter

logger = logging.getLogger(__name__)

_LPARAM = ctypes.c_longlong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_long


# unrar's dll.hpp wraps its structures in `#pragma pack(1)`. With natural
# alignment every field after FileAttr sits 4 bytes too far (the char*/wchar_t*
# members get padded), which silently shifts RedirType, the hash and all the
# high-precision times. Verified against UnRAR64.dll: with this layout MtimeLow/
# MtimeHigh hold the archived FILETIME; with the unpacked one they do not.
class RAROpenArchiveDataEx(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("ArcName", ctypes.c_char_p),
        ("ArcNameW", ctypes.c_wchar_p),
        ("OpenMode", ctypes.c_uint),
        ("OpenResult", ctypes.c_uint),
        ("CmtBuf", ctypes.c_char_p),
        ("CmtBufSize", ctypes.c_uint),
        ("CmtSize", ctypes.c_uint),
        ("CmtState", ctypes.c_uint),
        ("Flags", ctypes.c_uint),
        ("Callback", ctypes.c_void_p),
        ("UserData", _LPARAM),
        ("OpFlags", ctypes.c_uint),
        ("CmtBufW", ctypes.c_wchar_p),
        ("MarkOfTheWeb", ctypes.c_wchar_p),
        ("Reserved", ctypes.c_uint * 25),      # >= the DLL's own tail
    ]


class RARHeaderDataEx(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("ArcName", ctypes.c_char * 1024),
        ("ArcNameW", ctypes.c_wchar * 1024),
        ("FileName", ctypes.c_char * 1024),
        ("FileNameW", ctypes.c_wchar * 1024),
        ("Flags", ctypes.c_uint),
        ("PackSize", ctypes.c_uint),
        ("PackSizeHigh", ctypes.c_uint),
        ("UnpSize", ctypes.c_uint),
        ("UnpSizeHigh", ctypes.c_uint),
        ("HostOS", ctypes.c_uint),
        ("FileCRC", ctypes.c_uint),
        ("FileTime", ctypes.c_uint),
        ("UnpVer", ctypes.c_uint),
        ("Method", ctypes.c_uint),
        ("FileAttr", ctypes.c_uint),
        ("CmtBuf", ctypes.c_char_p),
        ("CmtBufSize", ctypes.c_uint),
        ("CmtSize", ctypes.c_uint),
        ("CmtState", ctypes.c_uint),
        ("DictSize", ctypes.c_uint),
        ("HashType", ctypes.c_uint),
        ("Hash", ctypes.c_char * 32),
        ("RedirType", ctypes.c_uint),
        ("RedirName", ctypes.c_wchar_p),
        ("RedirNameSize", ctypes.c_uint),
        ("DirTarget", ctypes.c_uint),
        ("MtimeLow", ctypes.c_uint),
        ("MtimeHigh", ctypes.c_uint),
        ("CtimeLow", ctypes.c_uint),
        ("CtimeHigh", ctypes.c_uint),
        ("AtimeLow", ctypes.c_uint),
        ("AtimeHigh", ctypes.c_uint),
        ("ArcNameEx", ctypes.c_wchar_p),
        ("ArcNameExSize", ctypes.c_uint),
        ("FileNameEx", ctypes.c_wchar_p),
        ("FileNameExSize", ctypes.c_uint),
        ("Reserved", ctypes.c_uint * 988),     # >= the DLL's own tail (982)
    ]


RAR_VOL_ASK = 0        # the next volume could not be opened: supply a path or give up
RAR_VOL_NOTIFY = 1     # the next volume was opened: last chance to refuse it

_ERROR_NAMES = {
    11: "out of memory", 12: "bad data (CRC error)", 13: "bad archive", 14: "unknown format",
    15: "cannot open volume", 16: "cannot create file", 17: "close error", 18: "read error",
    19: "write error", 20: "buffer too small", 21: "unknown error", 22: "password required",
    23: "reference error", 24: "wrong password",
}

# Volume gate: called as gate(path, found). Return True to use that volume,
# a str to use another path instead (only meaningful when found is False),
# or False to abort the extraction.
VolumeGate = Callable[[str, bool], Union[bool, str]]

_dll = None
_dll_tried = False
_dll_lock = threading.Lock()


def _load_dll():
    """Load UnRAR64.dll once (bundled copy first). Returns the WinDLL or None."""
    global _dll, _dll_tried
    with _dll_lock:
        if _dll_tried:
            return _dll
        _dll_tried = True
        if sys.platform != "win32":
            return None
        candidates = []
        if hasattr(sys, "_MEIPASS"):
            candidates.append(Path(sys._MEIPASS) / "tools" / "UnRAR64.dll")
        candidates.append(Path(__file__).resolve().parent.parent.parent / "tools" / "UnRAR64.dll")
        candidates += ["UnRAR64.dll", "unrar64.dll"]
        for cand in candidates:
            try:
                dll = ctypes.WinDLL(str(cand))
            except OSError:
                continue
            dll.RAROpenArchiveEx.argtypes = [ctypes.POINTER(RAROpenArchiveDataEx)]
            dll.RAROpenArchiveEx.restype = ctypes.c_void_p
            dll.RARCloseArchive.argtypes = [ctypes.c_void_p]
            dll.RARCloseArchive.restype = ctypes.c_int
            dll.RARReadHeaderEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(RARHeaderDataEx)]
            dll.RARReadHeaderEx.restype = ctypes.c_int
            dll.RARProcessFileW.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                            ctypes.c_wchar_p, ctypes.c_wchar_p]
            dll.RARProcessFileW.restype = ctypes.c_int
            _dll = dll
            logger.info("UnRAR DLL loaded: %s", cand)
            break
        return _dll


def unrar_available() -> bool:
    return _load_dll() is not None


@dataclass
class UnrarResult:
    ok: bool
    files: List[Path] = field(default_factory=list)
    bytes_written: int = 0
    reason: str = ""
    need_password: bool = False
    cancelled: bool = False


def _long_path(p: Path) -> str:
    """Win32 long-path form for deep destinations (>= 240 chars)."""
    s = str(p)
    if len(s) >= 240 and not s.startswith("\\\\?\\"):
        s = os.path.abspath(s)
        if s.startswith("\\\\"):
            return "\\\\?\\UNC\\" + s[2:]
        return "\\\\?\\" + s
    return s


def _safe_relative(name: str) -> Optional[Path]:
    """Archive entry name -> relative path that cannot leave the destination:
    drive letters, leading separators and '..' / '.' components are dropped."""
    parts = []
    for part in name.replace("/", "\\").split("\\"):
        part = part.strip()
        if not part or part in (".", ".."):
            continue
        if len(part) == 2 and part[1] == ":":
            continue
        part = part.rstrip(". ") or "_"
        parts.append("".join("_" if (c in '<>:"|?*' or ord(c) < 32) else c for c in part))
    return Path(*parts) if parts else None


def _filetime_to_ns(low: int, high: int) -> int:
    ft = (high << 32) | low
    if ft <= 0:
        return 0
    return (ft - 116444736000000000) * 100


def _dostime_to_ns(dt: int) -> int:
    if not dt:
        return 0
    try:
        t = time.mktime((
            ((dt >> 25) & 0x7F) + 1980, (dt >> 21) & 0x0F, (dt >> 16) & 0x1F,
            (dt >> 11) & 0x1F, (dt >> 5) & 0x3F, (dt & 0x1F) * 2, 0, 0, -1))
        return int(t * 1_000_000_000)
    except (ValueError, OverflowError):
        return 0


class UnrarStreamExtractor:
    """Extract one RAR set (given its FIRST volume) into ``dest_dir``.

    Parameters
    ----------
    wait_for_volume : gate(path, found) -> True | str | False, optional
        Called before each next volume is used. Lets the caller block until a
        volume that is still downloading is complete, redirect to another path,
        or abort. Without it, present volumes are used and a missing one fails.
    stop_flag : callable -> bool, optional
        Polled while data flows; True aborts.
    on_progress : callable(bytes_written, current_name), optional
        Throttled (~4 Hz).
    big_file_threshold, block :
        Files at least ``big_file_threshold`` bytes go through the unbuffered
        OverlappedWriter (``block``-sized writes); smaller ones use ordinary
        buffered I/O, which is faster for many little files.
    """

    def __init__(self, first_volume, dest_dir, password: Optional[str] = None,
                 wait_for_volume: Optional[VolumeGate] = None,
                 stop_flag: Optional[Callable[[], bool]] = None,
                 on_progress: Optional[Callable[[int, str], None]] = None,
                 big_file_threshold: int = 16 * 1024 * 1024,
                 block: int = 64 * 1024 * 1024, protect_existing: bool = False):
        self.protect_existing = protect_existing
        self.first_volume = Path(first_volume)
        self.dest_dir = Path(dest_dir)
        self.password = password or ""
        self.wait_for_volume = wait_for_volume
        self.stop_flag = stop_flag
        self.on_progress = on_progress
        self.big_file_threshold = big_file_threshold
        self.block = block

        self._writer: Optional[OverlappedWriter] = None
        self._plain = None                       # buffered file object for small files
        self._bytes = 0
        # Sum of the unpacked sizes announced by the file headers met so far:
        # exact from the first header for a one-file archive, a lower bound of
        # the total otherwise. Lets a caller show bytes against a total.
        self.unpacked_seen = 0
        self._current_name = ""
        self._last_progress = 0.0
        self._password_asked = False
        self._cancelled = False
        self._cb_error: Optional[BaseException] = None
        self._asks_in_a_row = 0
        self._created_files: List[Path] = []
        self._created_dirs: List[Path] = []

    # ------------------------------------------------------------------
    # DLL callback
    # ------------------------------------------------------------------
    def _stopping(self) -> bool:
        return bool(self.stop_flag and self.stop_flag())

    def _callback(self, msg: int, _user: int, p1: int, p2: int) -> int:
        # ctypes swallows exceptions raised in callbacks: record and abort.
        try:
            if msg == UCM_PROCESSDATA:
                if self._stopping():
                    self._cancelled = True
                    return -1
                if p1 and p2 > 0:
                    if self._writer is not None:
                        self._writer.write_from_address(p1, p2)
                    elif self._plain is not None:
                        self._plain.write(ctypes.string_at(p1, p2))
                    self._bytes += p2
                    cb = self.on_progress
                    if cb is not None:
                        now = time.monotonic()
                        if now - self._last_progress >= 0.25:
                            self._last_progress = now
                            cb(self._bytes, self._current_name)
                return 1

            if msg == UCM_NEEDPASSWORDW:
                self._password_asked = True
                if not self.password or not p1 or p2 <= 1:
                    return -1
                (ctypes.c_wchar * p2).from_address(p1).value = self.password[:p2 - 1]
                return 1

            if msg == UCM_NEEDPASSWORD:
                self._password_asked = True
                if not self.password or not p1 or p2 <= 1:
                    return -1
                raw = self.password.encode("utf-8", "replace")[:p2 - 1]
                ctypes.memmove(p1, raw, len(raw))
                ctypes.memset(p1 + len(raw), 0, 1)
                return 1

            if msg == UCM_CHANGEVOLUMEW:
                if self._stopping():
                    self._cancelled = True
                    return -1
                found = (p2 == RAR_VOL_NOTIFY)
                name = ctypes.wstring_at(p1) if p1 else ""
                if found:
                    self._asks_in_a_row = 0
                else:
                    self._asks_in_a_row += 1
                    if self._asks_in_a_row > 3:      # the answer did not help: stop looping
                        return -1
                gate = self.wait_for_volume
                if gate is None:
                    return 1 if found else -1
                answer = gate(name, found)
                if answer is True:
                    return 1
                if isinstance(answer, str) and answer and not found and p1:
                    (ctypes.c_wchar * 1024).from_address(p1).value = answer[:1023]
                    return 1
                return -1

            if msg == UCM_CHANGEVOLUME:
                return 1          # ANSI twin of the message above; the W one decides

            return 1
        except BaseException as e:
            self._cb_error = e
            return -1

    # ------------------------------------------------------------------
    # per-entry output
    # ------------------------------------------------------------------
    def _mkdirs(self, d: Path) -> None:
        missing = []
        cur = d
        while not cur.exists():
            missing.append(cur)
            if cur.parent == cur:
                break
            cur = cur.parent
        d.mkdir(parents=True, exist_ok=True)
        self._created_dirs.extend(reversed(missing))

    def _open_output(self, target: Path, size: int) -> None:
        self._mkdirs(target.parent)
        if size >= self.big_file_threshold:
            self._writer = OverlappedWriter(_long_path(target), block=self.block,
                                            expected_size=size, exclusive=self.protect_existing)
        else:
            self._plain = open(_long_path(target), "xb" if self.protect_existing else "wb")
        self._created_files.append(target)

    def _close_output(self, ok: bool) -> None:
        w, f = self._writer, self._plain
        self._writer = self._plain = None
        if w is not None:
            if ok:
                w.close()
            else:
                w.abort()
        if f is not None:
            f.close()

    def _cleanup(self) -> None:
        """Remove everything this run created (files, then now-empty dirs)."""
        try:
            self._close_output(ok=False)
        except Exception:
            pass
        for p in self._created_files:
            try:
                os.unlink(_long_path(p))
            except OSError:
                pass
        for d in reversed(self._created_dirs):
            try:
                os.rmdir(_long_path(d))
            except OSError:
                pass
        self._created_files = []
        self._created_dirs = []

    def _fail(self, reason: str, need_password: bool = False) -> UnrarResult:
        self._cleanup()
        logger.warning("[UNRAR] %s: %s", self.first_volume.name, reason)
        return UnrarResult(False, reason=reason, need_password=need_password,
                           cancelled=self._cancelled)

    def _describe(self, code: int) -> str:
        if self._cancelled:
            return "cancelled"
        if self._cb_error is not None:
            return f"output error: {self._cb_error}"
        return _ERROR_NAMES.get(code, f"UnRAR error {code}")

    # ------------------------------------------------------------------
    def run(self) -> UnrarResult:
        dll = _load_dll()
        if dll is None:
            return UnrarResult(False, reason="UnRAR DLL not available")

        callback = UNRARCALLBACK(self._callback)          # keep alive for the whole run
        arc = RAROpenArchiveDataEx()
        arc.ArcNameW = str(self.first_volume)
        arc.OpenMode = RAR_OM_EXTRACT
        arc.Callback = ctypes.cast(callback, ctypes.c_void_p).value
        arc.UserData = 0

        handle = dll.RAROpenArchiveEx(ctypes.byref(arc))
        if not handle or arc.OpenResult != ERAR_SUCCESS:
            code = arc.OpenResult
            if handle:
                dll.RARCloseArchive(handle)
            need_pw = code in (ERAR_MISSING_PASSWORD, ERAR_BAD_PASSWORD) or (
                self._password_asked and code in (ERAR_BAD_DATA, ERAR_BAD_ARCHIVE,
                                                  ERAR_UNKNOWN_FORMAT, ERAR_EOPEN))
            return self._fail(f"open failed: {self._describe(code)}", need_password=need_pw)

        files: List[Path] = []
        started = time.monotonic()
        try:
            hdr = RARHeaderDataEx()
            first = True
            while True:
                rc = dll.RARReadHeaderEx(handle, ctypes.byref(hdr))
                if rc == ERAR_END_ARCHIVE:
                    break
                if rc != ERAR_SUCCESS:
                    need_pw = rc in (ERAR_MISSING_PASSWORD, ERAR_BAD_PASSWORD) or (
                        self._password_asked and not self.password)
                    return self._fail(f"header read failed: {self._describe(rc)}",
                                      need_password=need_pw)
                if first and (hdr.Flags & RHDF_SPLITBEFORE):
                    return self._fail("not the first volume of the set")
                first = False

                rel = _safe_relative(hdr.FileNameW)
                is_dir = bool(hdr.Flags & RHDF_DIRECTORY)
                if rel is None or hdr.RedirType:
                    # nameless entry, or a link/redirect: never materialise it
                    rc = dll.RARProcessFileW(handle, RAR_SKIP, None, None)
                    if rc != ERAR_SUCCESS:
                        return self._fail(f"skip failed: {self._describe(rc)}")
                    continue
                target = self.dest_dir / rel
                if is_dir:
                    self._mkdirs(target)
                    rc = dll.RARProcessFileW(handle, RAR_SKIP, None, None)
                    if rc != ERAR_SUCCESS:
                        return self._fail(f"skip failed: {self._describe(rc)}")
                    continue

                size = (hdr.UnpSizeHigh << 32) | hdr.UnpSize
                self.unpacked_seen += max(0, int(size))
                self._current_name = rel.name
                try:
                    self._open_output(target, size)
                except OSError as e:
                    return self._fail(f"cannot create {rel}: {e}")

                rc = dll.RARProcessFileW(handle, RAR_TEST, None, None)
                ok = (rc == ERAR_SUCCESS and self._cb_error is None and not self._cancelled)
                try:
                    self._close_output(ok)
                except OSError as e:
                    return self._fail(f"write failed for {rel}: {e}")
                if not ok:
                    need_pw = rc in (ERAR_MISSING_PASSWORD, ERAR_BAD_PASSWORD) or (
                        rc == ERAR_BAD_DATA and bool(hdr.Flags & RHDF_ENCRYPTED)
                        and self._password_asked)
                    return self._fail(f"{rel}: {self._describe(rc)}", need_password=need_pw)

                mtime_ns = _filetime_to_ns(hdr.MtimeLow, hdr.MtimeHigh) or _dostime_to_ns(hdr.FileTime)
                if mtime_ns > 0:
                    try:
                        os.utime(_long_path(target), ns=(mtime_ns, mtime_ns))
                    except OSError:
                        pass
                files.append(target)
        except BaseException as e:
            self._cleanup()
            if not isinstance(e, Exception):
                raise
            logger.exception("[UNRAR] unexpected failure")
            return UnrarResult(False, reason=f"unexpected error: {e}")
        finally:
            dll.RARCloseArchive(handle)

        if not files:
            return self._fail("archive contains no files")
        elapsed = max(time.monotonic() - started, 1e-6)
        logger.info("[UNRAR] %s: %d file(s), %.0f MB in %.1fs (%.0f MB/s)",
                    self.first_volume.name, len(files), self._bytes / 1e6, elapsed,
                    self._bytes / 1e6 / elapsed)
        cb = self.on_progress
        if cb is not None:
            try:
                cb(self._bytes, "")
            except Exception:
                pass
        return UnrarResult(True, files=files, bytes_written=self._bytes)
