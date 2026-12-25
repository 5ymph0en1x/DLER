"""Archives 7-Zip can read, extracted by 7z.exe but WRITTEN by this program.

The unbuffered writer receives the extracted stream in large blocks and
reports byte-level progress while the archive is being read.

How:

    7z l -slt   -> every entry with its size, CRC and date, in archive order
    7z x -so    -> the data of every file, concatenated in that same order,
                   on a pipe; 7z still does all the reading, decrypting and
                   decompressing
    this module -> cuts the stream at the listed sizes, writes each file
                   (OverlappedWriter for the large ones), checks each CRC

The CRC check is what makes cutting a concatenated stream safe: if the order
or a size were ever not what the listing says, the first file would fail its
CRC. An archive whose listing has no CRC for one of several files is therefore
left to the regular ``7z x``.

Safety contract (same as ``unrar_extract``): the input volumes are never
touched, and on ANY failure everything this attempt created is removed so the
caller can fall back to ``7z x`` from a clean destination.
"""
from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .unbuffered_writer import OverlappedWriter
from .unrar_extract import _long_path, _safe_relative

logger = logging.getLogger(__name__)

MIB = 1024 * 1024
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Streaming pays when the bytes are in large files (the unbuffered writer);
# an archive of many small files is as well served by 7z itself.
MIN_TOTAL = 256 * MIB
BIG_FILE = 16 * MIB
MIN_BIG_SHARE = 0.80


@dataclass
class SevenZipEntry:
    path: str
    size: int = 0
    crc: Optional[int] = None
    is_dir: bool = False
    mtime_ns: int = 0
    encrypted: bool = False


@dataclass
class SevenZipStreamResult:
    ok: bool = False
    files: List[Path] = field(default_factory=list)
    bytes_written: int = 0
    reason: str = ""
    cancelled: bool = False
    need_password: bool = False


def _password_arg(password: Optional[str]) -> str:
    return f"-p{password}" if password else "-p"        # bare -p: never prompt


def _parse_time(text: str) -> int:
    """'2000-01-01 10:30:00.1234567' (local time) -> ns since the epoch, 0 if unknown."""
    text = (text or "").strip()
    if not text:
        return 0
    head, _, frac = text.partition(".")
    try:
        base = datetime.strptime(head, "%Y-%m-%d %H:%M:%S").timestamp()
    except (ValueError, OSError, OverflowError):
        return 0
    frac = (frac + "000000000")[:9]
    return int(base) * 1_000_000_000 + (int(frac) if frac.isdigit() else 0)


def parse_listing(text: str) -> List[SevenZipEntry]:
    """Entries of a ``7z l -slt -ba`` output, in the order 7z gave them."""
    entries: List[SevenZipEntry] = []
    cur: Optional[dict] = None

    def flush() -> None:
        nonlocal cur
        if cur and cur.get("Path"):
            attrs = cur.get("Attributes", "")
            crc_text = cur.get("CRC", "").strip()
            try:
                crc = int(crc_text, 16) if crc_text else None
            except ValueError:
                crc = None
            try:
                size = int(cur.get("Size", "0") or 0)
            except ValueError:
                size = 0
            entries.append(SevenZipEntry(
                path=cur["Path"], size=max(0, size), crc=crc,
                is_dir=(cur.get("Folder", "").strip() == "+"
                        or "D" in attrs.split(" ")[0].upper()),
                mtime_ns=_parse_time(cur.get("Modified", "")),
                encrypted=cur.get("Encrypted", "").strip() == "+"))
        cur = None

    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        if not line.strip():
            flush()
            continue
        key, sep, value = line.partition(" = ")
        if not sep:
            key, sep, value = line.partition(" =")       # "CRC = " printed as "CRC ="
            if not sep:
                continue
        if key == "Path" and cur is not None and "Path" in cur:
            flush()
        if cur is None:
            cur = {}
        cur[key.strip()] = value
    flush()
    return entries


def list_entries(sevenzip: str, archive: Path, password: Optional[str] = None,
                 timeout: float = 300.0) -> Tuple[Optional[List[SevenZipEntry]], str]:
    """(entries, "") or (None, reason); reason is "password" when 7z refused
    the password, any other text when the archive could not be listed."""
    cmd = [str(sevenzip), "l", "-slt", "-ba", "-sccUTF-8", _password_arg(password), str(archive)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=str(Path(archive).parent),
                           creationflags=_NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"cannot list: {e}"
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    if r.returncode != 0:
        if "password" in (out + err).lower():
            return None, "password"
        return None, f"7z l exit {r.returncode}: {(err or out).strip()[:200]}"
    return parse_listing(out), ""


def worth_streaming(entries: List[SevenZipEntry]) -> bool:
    """True when this archive should go through the stream path: its bytes
    are in large files, and the stream can be cut safely (see module doc)."""
    files = [e for e in entries if not e.is_dir and e.size > 0]
    if not files:
        return False
    total = sum(e.size for e in files)
    if total < MIN_TOTAL:
        return False
    if sum(e.size for e in files if e.size >= BIG_FILE) < MIN_BIG_SHARE * total:
        return False
    if len(files) > 1 and any(e.crc is None for e in files):
        return False
    return True


class SevenZipStreamExtractor:
    """Extract ``archive`` (first volume of a split set, or a single file)
    into ``dest_dir``.

    stop_flag : callable -> bool, polled while data flows; True aborts.
    on_progress : callable(bytes_written, current_name), throttled (~4 Hz).
    entries : the listing, when the caller already has it.
    """

    def __init__(self, sevenzip: str, archive, dest_dir, password: Optional[str] = None,
                 stop_flag: Optional[Callable[[], bool]] = None,
                 on_progress: Optional[Callable[[int, str], None]] = None,
                 threads: int = 0, entries: Optional[List[SevenZipEntry]] = None,
                 big_file_threshold: Optional[int] = None, block: int = 64 * MIB,
                 on_process: Optional[Callable[[subprocess.Popen], None]] = None):
        self.sevenzip = str(sevenzip)
        self.archive = Path(archive)
        self.dest_dir = Path(dest_dir)
        self.password = password or ""
        self.stop_flag = stop_flag
        self.on_progress = on_progress
        self.threads = int(threads or 0)
        self.entries = entries
        self.big_file_threshold = BIG_FILE if big_file_threshold is None else big_file_threshold
        self.block = block
        self.on_process = on_process
        self.unpacked_total = sum(e.size for e in entries or [] if not e.is_dir)
        self._bytes = 0
        self._last_progress = 0.0
        self._created_files: List[Path] = []
        self._created_dirs: List[Path] = []

    # ------------------------------------------------------------------
    def _stopping(self) -> bool:
        return bool(self.stop_flag and self.stop_flag())

    def _progress(self, name: str, force: bool = False) -> None:
        cb = self.on_progress
        if cb is None:
            return
        now = time.monotonic()
        if force or now - self._last_progress >= 0.25:
            self._last_progress = now
            try:
                cb(self._bytes, name)
            except Exception:
                pass

    def _make_parent(self, target: Path) -> None:
        missing = []
        d = target.parent
        while d != self.dest_dir and not d.exists():
            missing.append(d)
            d = d.parent
        target.parent.mkdir(parents=True, exist_ok=True)
        self._created_dirs.extend(reversed(missing))

    def _cleanup(self) -> None:
        for f in reversed(self._created_files):
            try:
                os.unlink(_long_path(f))
            except OSError:
                pass
        for d in reversed(self._created_dirs):
            try:
                os.rmdir(_long_path(d))
            except OSError:
                pass
        self._created_files.clear()
        self._created_dirs.clear()

    # ------------------------------------------------------------------
    def _write_big(self, out, target: Path, e: SevenZipEntry) -> int:
        w = OverlappedWriter(_long_path(target), block=self.block, expected_size=e.size,
                             track_crc=True)
        try:
            left = e.size
            while left > 0:
                if self._stopping():
                    raise _Cancelled()
                n = w.fill_from(out, limit=left)
                if not n:
                    raise _StreamError(f"7z stopped {left} bytes before the end of {e.path}")
                left -= n
                self._bytes += n
                self._progress(e.path)
            crc = w.crc32
            w.close()
            return crc
        except BaseException:
            w.abort()
            raise

    def _write_small(self, out, target: Path, e: SevenZipEntry) -> int:
        crc = 0
        left = e.size
        with open(_long_path(target), "wb") as f:
            while left > 0:
                if self._stopping():
                    raise _Cancelled()
                data = out.read(min(left, MIB))
                if not data:
                    raise _StreamError(f"7z stopped {left} bytes before the end of {e.path}")
                f.write(data)
                crc = zlib.crc32(data, crc)
                left -= len(data)
                self._bytes += len(data)
        self._progress(e.path)
        return crc & 0xFFFFFFFF

    def run(self) -> SevenZipStreamResult:
        res = SevenZipStreamResult()
        if self.entries is None:
            entries, why = list_entries(self.sevenzip, self.archive, self.password or None)
            if entries is None:
                res.need_password = why == "password"
                res.reason = "Wrong password" if res.need_password else why
                return res
            self.entries = entries
            self.unpacked_total = sum(e.size for e in entries if not e.is_dir)

        cmd = [self.sevenzip, "x", "-so", "-y", "-bd", _password_arg(self.password or None)]
        if self.threads > 0:
            cmd.append(f"-mmt={self.threads}")
        cmd.append(str(self.archive))
        errors: List[bytes] = []
        proc = None
        try:
            self.dest_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, bufsize=0,
                                    cwd=str(self.archive.parent), creationflags=_NO_WINDOW)
            if self.on_process is not None:
                try:
                    self.on_process(proc)
                except Exception:
                    pass
            drain = threading.Thread(target=lambda: errors.append(proc.stderr.read()),
                                     name="7z-stderr", daemon=True)
            drain.start()
            out = proc.stdout
            dated: List[Tuple[Path, int]] = []

            for e in self.entries:
                rel = _safe_relative(e.path)
                if rel is None:
                    if e.is_dir or e.size == 0:
                        continue
                    raise _StreamError(f"unusable path in the archive: {e.path!r}")
                target = self.dest_dir / rel
                if e.is_dir:
                    if not target.exists():
                        self._make_parent(target / "x")
                    dated.append((target, e.mtime_ns))
                    continue
                self._make_parent(target)
                self._created_files.append(target)
                if e.size == 0:
                    open(_long_path(target), "wb").close()
                elif e.size >= self.big_file_threshold:
                    crc = self._write_big(out, target, e)
                else:
                    crc = self._write_small(out, target, e)
                if e.size > 0 and e.crc is not None and crc != e.crc:
                    if e.encrypted:
                        res.need_password = True
                        raise _StreamError("Wrong password")
                    raise _StreamError(f"CRC mismatch on {e.path} "
                                       f"({crc:08X}, listed {e.crc:08X})")
                res.files.append(target)
                dated.append((target, e.mtime_ns))

            if out.read(1):
                raise _StreamError("7z sent more data than its listing announced")
            rc = proc.wait()
            drain.join(5)
            text = b"".join(x for x in errors if x).decode("utf-8", "replace")
            if rc != 0:
                if "password" in text.lower():
                    res.need_password = True
                    raise _StreamError("Wrong password")
                raise _StreamError(f"7z exit {rc}: {text.strip()[:200]}")

            for target, mtime_ns in reversed(dated):          # files, then their folders
                if mtime_ns > 0:
                    try:
                        os.utime(_long_path(target), ns=(mtime_ns, mtime_ns))
                    except OSError:
                        pass
            res.ok = True
            res.bytes_written = self._bytes
            self._progress("", force=True)
            return res
        except _Cancelled:
            res.cancelled = True
            res.reason = "cancelled"
        except _StreamError as e:
            res.reason = str(e)
        except Exception as e:                                # disk full, pipe broken, ...
            res.reason = f"{type(e).__name__}: {e}"
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(10)
            except Exception:
                pass
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except Exception:
                    pass
        self._cleanup()
        res.ok = False
        res.files = []
        return res


class _Cancelled(Exception):
    pass


class _StreamError(Exception):
    pass
