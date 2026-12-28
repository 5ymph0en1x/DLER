"""RAM-first scratch writer for the download engine ("RAM -> SSD cooperation").

Out-of-order cached writes can trigger NTFS zero-filling and compete
with extraction on the same storage controller. This spool batches the
segments into sequential writes and bounds pending work.

RamSpool keeps the disk out of the hot path:

    writer threads --memcpy--> RAM chunks (64 MiB) --one WriteFile each--> SSD
                                (any order)          (file order, unbuffered)

* each byte reaches the SSD exactly once, in large sequential unbuffered
  requests (3.2 GB/s alone; 1.0-1.5 GB/s while the HDD array is busy);
* RAM is the elastic buffer between the network and the SSD, bounded by a
  budget: when it is full the writer threads wait (back-pressure) — and if the
  budget is full only because one early segment is late, the oldest chunk is
  written as it is and the late bytes are patched in afterwards, so the
  download can never deadlock on its own disorder;
* a file is readable by another handle while it is written, and
  ``on_progress(key, n)`` announces only bytes that are final on disk.

One sink serializes writes and patches. Its final queue marker transfers
handle ownership to the file finalizer, so a slow Windows close does not
block writes to other files. The caller waits for both steps.
"""
from __future__ import annotations

import ctypes
import logging
import mmap
import os
import queue
import threading
import time
from bisect import bisect_right
from ctypes import wintypes
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

MIB = 1024 * 1024
DEFAULT_CHUNK = 64 * MIB
HEAD_BYTES = 64 * 1024          # kept aside for peek() (archive header probing)

_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                 ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _k32.WriteFile.restype = wintypes.BOOL
    _k32.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                               ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    _k32.SetFilePointerEx.restype = wintypes.BOOL
    _k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong,
                                      ctypes.c_void_p, wintypes.DWORD]
    _k32.SetEndOfFile.restype = wintypes.BOOL
    _k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

_GENERIC_WRITE = 0x40000000
_FILE_SHARE_ALL = 0x1 | 0x2 | 0x4
_CREATE_ALWAYS = 2
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
_INVALID_HANDLE = ctypes.c_void_p(-1).value


def available_ram() -> int:
    """Physical memory currently available, in bytes (0 if unknown)."""
    if not _IS_WINDOWS:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            return 0
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return 0
    return int(st.ullAvailPhys)


def default_budget() -> int:
    """RAM the spool may hold when the user gave no figure: a quarter of what
    is free right now, between 256 MiB and 32 GiB."""
    avail = available_ram()
    if avail <= 0:
        return 2 * 1024 * MIB
    return max(256 * MIB, min(32 * 1024 * MIB, avail // 4))


def chunk_for_budget(budget: int) -> int:
    """Largest chunk that still leaves the budget a useful number of them."""
    for c in (64 * MIB, 32 * MIB, 16 * MIB, 8 * MIB, 4 * MIB):
        if budget >= 32 * c:
            return c
    return 4 * MIB


ARTICLE_BYTES = 768 * 1024      # a typical article: sizes the hand-off queues
QUEUE_FLOOR = 64                # articles a bounded queue always keeps


def queue_caps(raw: int, write: int, avail: int = -1) -> tuple:
    """Bounds of the raw and write queues, in articles, limited by RAM.

    The queues are counted in articles, so the bytes they hold follow the
    configuration and not the machine: 16000 + 8000 articles are about 18 GiB
    once the disk falls behind, next to the spool budget. Together they may
    hold a quarter of the RAM that is free now (the spool's own rule); above
    that both shrink in proportion. 0 (unbounded) is left as it is."""
    raw, write = max(0, int(raw or 0)), max(0, int(write or 0))
    if avail < 0:
        avail = available_ram()
    budget = (avail // 4 if avail > 0 else 2 * 1024 * MIB) // ARTICLE_BYTES
    wanted = raw + write
    if wanted <= budget:
        return raw, write

    def cut(n: int) -> int:
        return n if n <= QUEUE_FLOOR else max(QUEUE_FLOOR, n * budget // wanted)

    capped = cut(raw), cut(write)
    logger.info("[QUEUES] limited by free RAM (%.1f GiB): raw %d -> %d, write %d -> %d",
                avail / (1024 * MIB), raw, capped[0], write, capped[1])
    return capped


class _Chunk:
    __slots__ = ("mm", "cobj", "addr", "ranges")

    def __init__(self, size: int):
        self.mm = mmap.mmap(-1, size)                 # page-aligned, zero-filled
        self.cobj = ctypes.c_char.from_buffer(self.mm)
        self.addr = ctypes.addressof(self.cobj)
        self.ranges: List[List[int]] = []             # received [start, end), sorted, disjoint

    def add(self, a: int, b: int) -> None:
        r = self.ranges
        if not r:
            r.append([a, b]); return
        last = r[-1]
        if a == last[1]:                              # the common case: in order
            last[1] = b; return
        i = bisect_right(r, [a, float("inf")])        # first range starting after a
        if i > 0 and r[i - 1][1] >= a:                # touches / overlaps the one before
            i -= 1
            if b > r[i][1]:
                r[i][1] = b
        else:
            r.insert(i, [a, b])
        j = i + 1                                     # swallow the ranges it now reaches
        while j < len(r) and r[j][0] <= r[i][1]:
            if r[j][1] > r[i][1]:
                r[i][1] = r[j][1]
            del r[j]

    def covers(self, n: int) -> bool:
        r = self.ranges
        return n <= 0 or (len(r) >= 1 and r[0][0] == 0 and r[0][1] >= n)

    def zero_gaps(self, n: int) -> None:
        """Zero every byte of [0, n) that was never received (the buffer is
        recycled: a gap would otherwise hold another file's bytes)."""
        pos = 0
        for a, b in self.ranges:
            if a >= n:
                break
            if a > pos:
                ctypes.memset(self.addr + pos, 0, a - pos)
            pos = max(pos, b)
        if pos < n:
            ctypes.memset(self.addr + pos, 0, n - pos)

    def free(self) -> None:
        self.cobj = None
        try:
            self.mm.close()
        except Exception:
            pass


class _SpoolFile:
    __slots__ = ("key", "path", "alloc", "real_size", "lock", "chunks", "seal_idx", "high",
                 "handle", "bf", "patch_fd", "disk_off", "holes", "final", "head",
                 "drained", "closed", "error", "closing", "final_size")

    def __init__(self, key, path: Path, alloc: int):
        self.key = key
        self.path = Path(path)
        self.alloc = max(0, int(alloc))
        self.real_size = 0
        self.lock = threading.Lock()
        self.chunks: Dict[int, _Chunk] = {}
        self.seal_idx = 0               # next chunk index to hand to the sink
        self.high = 0                   # highest byte accepted
        self.handle = None              # unbuffered sequential handle
        self.bf = None                  # buffered fallback
        self.patch_fd = -1
        self.disk_off = 0
        self.holes: Dict[int, tuple] = {}     # chunk idx written incomplete -> (ranges, expected)
        self.final = 0                  # bytes final on disk from offset 0
        self.head = None
        self.drained = threading.Event()
        self.closed = False
        self.error: Optional[BaseException] = None
        self.closing = False
        self.final_size = 0


class RamSpool:
    def __init__(self, budget_bytes: int = 0, chunk: int = 0, sector: int = 4096,
                 on_progress: Optional[Callable[[object, int], None]] = None,
                 name: str = "ram-spool"):
        self.sector = sector
        budget = int(budget_bytes) if budget_bytes and budget_bytes > 0 else default_budget()
        chunk = int(chunk) if chunk and chunk > 0 else chunk_for_budget(budget)
        self.chunk = max(sector, (chunk // sector) * sector)
        self.budget = max(budget, 4 * self.chunk)
        self.on_progress = on_progress

        self._files: Dict[object, _SpoolFile] = {}
        self._files_lock = threading.Lock()
        self._cv = threading.Condition()        # guards _ram, _pool, _waiters, _closed
        self._ram = 0
        self._pool: List[_Chunk] = []
        self._waiters = 0
        self._relief_pending = False
        self._closed = False
        self._q: "queue.SimpleQueue" = queue.SimpleQueue()
        self._zeros: Optional[_Chunk] = None    # shared all-zero chunk (sink thread only)

        self.ram_peak = 0
        self.forced_flushes = 0
        self.patched_bytes = 0
        self.bytes_spooled = 0
        self.disk_bytes = self.disk_write_us = self.disk_write_max_us = self.disk_calls = 0
        self.disk_closes = self.disk_close_us = self.disk_close_max_us = 0

        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ API
    @property
    def ram_in_use(self) -> int:
        return self._ram

    def open(self, key, path, alloc_size: int = 0) -> None:
        """Create ``path`` (reserving ``alloc_size`` bytes) and start accepting
        data for it under ``key``."""
        f = _SpoolFile(key, path, alloc_size)
        self._open_handle(f)
        with self._files_lock:
            self._files[key] = f

    def write(self, key, pos: int, data) -> None:
        """Store ``data`` at byte offset ``pos`` of the file. Thread-safe. Blocks
        while the RAM budget is exhausted.

        There is deliberately NO "file size" hint here. A chunk goes to disk
        when every one of its bytes has been received, or when the file is
        closed — never because some header claimed the file ends there (yEnc
        ``size=`` fields are meaningless in some obfuscated posts; trusting
        them wrote half-filled chunks)."""
        f = self._files[key]
        src = memoryview(data)
        if src.ndim != 1 or src.format != "B":
            src = src.cast("B")
        n = len(src)
        if n == 0:
            return
        chunk = self.chunk
        off = 0
        spare: Optional[_Chunk] = None
        try:
            while off < n:
                p = pos + off
                idx = p // chunk
                rel = p - idx * chunk
                take = min(chunk - rel, n - off)
                with f.lock:
                    if f.error is not None:
                        raise f.error
                    if f.closing:
                        raise OSError(f"spool file {f.path.name} is closing")
                    if p < HEAD_BYTES:
                        self._keep_head(f, p, src[off:off + min(take, HEAD_BYTES - p)])
                    if idx < f.seal_idx:
                        # That chunk is already on its way to the disk (it was
                        # written incomplete under memory pressure, or this is a
                        # duplicate): patch the file once the chunk has landed.
                        self._q.put(("patch", f, p, bytes(src[off:off + take])))
                        if p + take > f.high:
                            f.high = p + take
                        off += take
                        continue
                    c = f.chunks.get(idx)
                    if c is None and spare is not None:
                        c = f.chunks[idx] = spare
                        spare = None
                    if c is not None:
                        c.mm[rel:rel + take] = src[off:off + take]
                        c.add(rel, rel + take)
                        if p + take > f.high:
                            f.high = p + take
                        off += take
                        self._seal_ready(f)
                        continue
                # need a buffer: take it WITHOUT the file lock (this may wait)
                spare = self._acquire()
        finally:
            if spare is not None:
                self._release(spare)

    def peek(self, key, n: int) -> bytes:
        """The first ``n`` bytes of the file (at most 64 KiB, and never past the
        highest byte received). Ranges not received yet read as zeros: the
        caller decides when the head is contiguous."""
        f = self._files[key]
        with f.lock:
            if f.head is None:
                return b""
            return bytes(f.head[:min(n, HEAD_BYTES, f.high)])

    def close(self, key, real_size: int = 0, report: Optional[dict] = None) -> int:
        """Finish the file: everything received is written, missing ranges are
        zeros, and the file ends at ``real_size`` or at the highest byte
        received, whichever is LARGER (received data is never cut off). Blocks
        until it is on disk and closed; returns the final size. Raises if a
        disk write failed.

        ``report`` (a dict), when given, receives the spool's own verdict:
        ``complete`` is True only if every byte of [0, size) was received;
        ``incomplete_chunks`` counts the chunks written with a gap. A caller
        that knows every article arrived can thus detect a writer-side fault
        instead of trusting the file blindly."""
        with self._files_lock:
            f = self._files.get(key)
        if f is None:
            raise KeyError(key)
        chunk = self.chunk
        with f.lock:
            if f.closing:
                size = None
            else:
                f.closing = True
                size = max(int(real_size or 0), f.high)
                f.final_size = size
                f.real_size = size
                last_idx = (size - 1) // chunk if size > 0 else -1
                for idx in range(f.seal_idx, last_idx + 1):
                    self._enqueue_chunk(f, idx, f.chunks.pop(idx, None))
                f.seal_idx = max(f.seal_idx, last_idx + 1)
                for idx in list(f.chunks):                       # data beyond the real size
                    self._release(f.chunks.pop(idx))
                self._q.put(("close", f))
        while not f.drained.wait(0.5):
            if not self._thread.is_alive():
                f.error = f.error or OSError("spool sink thread is gone")
                break
        # The FIFO barrier guarantees that all writes and progress callbacks
        # for this file have returned. Never hold a shared lock across close.
        with f.lock:
            if not f.closed:
                started = time.perf_counter_ns()
                self._finish_file(f)
                us = (time.perf_counter_ns() - started) // 1000
                f.closed = True
                with self._files_lock:
                    self.disk_closes += 1
                    self.disk_close_us += us
                    self.disk_close_max_us = max(self.disk_close_max_us, us)
                    if self._files.get(key) is f:
                        del self._files[key]
        if report is not None:
            report["incomplete_chunks"] = len(f.holes)
            report["complete"] = not f.holes and f.error is None
        if f.error is not None:
            raise f.error
        return f.final_size

    def shutdown(self) -> None:
        """Stop the sink, release every handle and buffer. Files that were not
        closed are left as they are on disk. Never raises."""
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._cv.notify_all()
        self._q.put(None)
        self._thread.join()
        with self._files_lock:
            files = list(self._files.values())
            self._files.clear()
        for f in files:
            with f.lock:
                f.closing = True
                for c in f.chunks.values():
                    c.free()
                f.chunks.clear()
                if not f.closed:
                    self._close_handles(f)
                    f.error = f.error or OSError("spool shut down")
                    f.closed = True
                f.drained.set()
        with self._cv:
            for c in self._pool:
                c.free()
            self._pool.clear()
            self._ram = 0
        if self._zeros is not None:
            self._zeros.free()
            self._zeros = None

    # ------------------------------------------------------------- internals
    def _keep_head(self, f: _SpoolFile, p: int, part) -> None:
        if f.head is None:
            f.head = bytearray(HEAD_BYTES)
        f.head[p:p + len(part)] = part

    def _expected(self, f: _SpoolFile, idx: int) -> int:
        """Bytes chunk ``idx`` must hold to be complete: a whole chunk, until
        close() has fixed where the file ends (``real_size`` is only set there)."""
        if f.real_size > 0:
            return max(0, min(self.chunk, f.real_size - idx * self.chunk))
        return self.chunk

    def _seal_ready(self, f: _SpoolFile) -> None:
        """Hand every complete chunk at the head of the file to the sink
        (file lock held)."""
        while True:
            c = f.chunks.get(f.seal_idx)
            if c is None:
                return
            want = self._expected(f, f.seal_idx)
            if want <= 0 or not c.covers(want):
                return
            del f.chunks[f.seal_idx]
            self._enqueue_chunk(f, f.seal_idx, c)
            f.seal_idx += 1

    def _enqueue_chunk(self, f: _SpoolFile, idx: int, c: Optional[_Chunk]) -> None:
        """Queue chunk ``idx`` for the disk. ``c`` is None when nothing was
        received for it: the sink then writes zeros from a shared buffer (no
        allocation, so the RAM budget holds even while relieving pressure)."""
        want = self._expected(f, idx)
        write_len = -(-want // self.sector) * self.sector
        if c is None:
            self._q.put(("chunk", f, idx, None, write_len, want, want <= 0))
            return
        complete = c.covers(want)
        c.zero_gaps(write_len)
        self._q.put(("chunk", f, idx, c, write_len, want, complete))

    def _acquire(self) -> _Chunk:
        """A chunk buffer, waiting for the RAM budget if needed. Never call it
        with a file lock held (the relief path needs those locks)."""
        with self._cv:
            while self._ram + self.chunk > self.budget and not self._closed:
                self._waiters += 1
                if not self._relief_pending:
                    self._relief_pending = True
                    self._q.put(("relief",))
                try:
                    self._cv.wait(0.25)
                finally:
                    self._waiters -= 1
            if self._closed:
                raise OSError("spool shut down")
            self._ram += self.chunk
            if self._ram > self.ram_peak:
                self.ram_peak = self._ram
            c = self._pool.pop() if self._pool else None
        if c is None:
            c = _Chunk(self.chunk)
        else:
            c.ranges = []
        return c

    def _release(self, c: _Chunk) -> None:
        with self._cv:
            self._ram -= self.chunk
            if self._closed:
                c.free()
            else:
                self._pool.append(c)
            self._cv.notify_all()

    # ---- disk (sink thread only, except _open_handle) ----------------------
    def _open_handle(self, f: _SpoolFile) -> None:
        f.path.parent.mkdir(parents=True, exist_ok=True)
        if _IS_WINDOWS:
            h = _k32.CreateFileW(str(f.path), _GENERIC_WRITE, _FILE_SHARE_ALL, None, _CREATE_ALWAYS,
                                 _FILE_FLAG_NO_BUFFERING | _FILE_FLAG_SEQUENTIAL_SCAN, None)
            if h and h != _INVALID_HANDLE and h != -1:
                f.handle = wintypes.HANDLE(h)
                if f.alloc > 0:
                    # Reserve the extent (no zero-fill: sequential writes from
                    # offset 0 advance the valid data length as they go).
                    size = -(-f.alloc // self.sector) * self.sector
                    if _k32.SetFilePointerEx(f.handle, size, None, 0):
                        _k32.SetEndOfFile(f.handle)
                    _k32.SetFilePointerEx(f.handle, 0, None, 0)
                return
        f.bf = open(f.path, "wb", buffering=0)
        if f.alloc > 0:
            try:
                f.bf.truncate(f.alloc)
            except OSError:
                pass

    def _record_write(self, start_ns: int, n: int):
        # The sink thread is the sole writer of these counters.
        us = (time.perf_counter_ns() - start_ns) // 1000
        self.disk_calls += 1
        self.disk_bytes += n
        self.disk_write_us += us
        self.disk_write_max_us = max(self.disk_write_max_us, us)

    def _disk_write(self, f: _SpoolFile, addr: int, n: int) -> None:
        """Append ``n`` bytes at ``addr`` to the file (one request)."""
        if f.handle is not None:
            written = wintypes.DWORD(0)
            ok = _k32.WriteFile(f.handle, ctypes.c_void_p(addr), n, ctypes.byref(written), None)
            if not ok or written.value != n:
                raise OSError(ctypes.get_last_error(),
                              f"WriteFile failed at offset {f.disk_off} of {f.path}")
        else:
            if f.bf.write((ctypes.c_char * n).from_address(addr)) != n:
                raise OSError("short scratch write")

    def _close_handles(self, f: _SpoolFile) -> None:
        if f.handle is not None:
            if not _k32.CloseHandle(f.handle):
                f.error = f.error or OSError(ctypes.get_last_error(), "scratch close failed")
            f.handle = None
        if f.bf is not None:
            try:
                f.bf.close()
            except Exception as exc:
                f.error = f.error or exc
            f.bf = None
        if f.patch_fd >= 0:
            try:
                os.close(f.patch_fd)
            except OSError as exc:
                f.error = f.error or exc
            f.patch_fd = -1

    def _sink_chunk(self, f: _SpoolFile, idx: int, c: Optional[_Chunk], write_len: int,
                    want: int, complete: bool) -> None:
        owned = c is not None
        try:
            if c is None:
                if self._zeros is None:
                    self._zeros = _Chunk(self.chunk)          # never written: all zeros
                c = self._zeros
            if f.error is None and write_len > 0:
                start = idx * self.chunk
                if f.disk_off != start:                       # defensive: never expected
                    if f.handle is not None:
                        _k32.SetFilePointerEx(f.handle, start, None, 0)
                    else:
                        f.bf.seek(start)
                    f.disk_off = start
                started = time.perf_counter_ns()
                self._disk_write(f, c.addr, write_len)
                self._record_write(started, write_len)
                f.disk_off = start + write_len
                self.bytes_spooled += want
                if not complete:
                    f.holes[idx] = ([list(r) for r in c.ranges] if owned else [], want)
                self._advance_final(f)
        except BaseException as e:
            if f.error is None:
                f.error = e
                logger.error(f"[SPOOL] write failed for {f.path.name}: {e}")
        finally:
            if owned:
                self._release(c)

    def _advance_final(self, f: _SpoolFile) -> None:
        """Recompute the contiguous final prefix and announce it if it grew."""
        if f.holes:
            water = min(f.holes) * self.chunk
        else:
            water = f.disk_off
        if f.real_size > 0:
            water = min(water, f.real_size)
        if water > f.final:
            f.final = water
            cb = self.on_progress
            if cb is not None:
                try:
                    cb(f.key, water)
                except Exception as e:
                    logger.debug(f"[SPOOL] on_progress error: {e}")

    def _sink_patch(self, f: _SpoolFile, pos: int, data: bytes) -> None:
        try:
            if f.error is not None:
                return
            started = time.perf_counter_ns()
            if f.handle is None and f.bf is not None:
                f.bf.seek(pos)
                if f.bf.write(data) != len(data):
                    raise OSError("short patch write")
                f.bf.seek(f.disk_off)
            else:
                if f.patch_fd < 0:
                    f.patch_fd = os.open(str(f.path), os.O_RDWR | getattr(os, "O_BINARY", 0))
                os.lseek(f.patch_fd, pos, os.SEEK_SET)
                if os.write(f.patch_fd, data) != len(data):
                    raise OSError("short patch write")
            self._record_write(started, len(data))
            self.patched_bytes += len(data)
            idx = pos // self.chunk
            hole = f.holes.get(idx)
            if hole is not None:
                ranges, want = hole
                probe = _Chunk.__new__(_Chunk)
                probe.ranges = ranges
                rel = pos - idx * self.chunk
                probe.add(rel, rel + len(data))
                if probe.covers(want):
                    del f.holes[idx]
                    self._advance_final(f)
        except BaseException as e:
            if f.error is None:
                f.error = e
                logger.error(f"[SPOOL] patch failed for {f.path.name}: {e}")

    def _settle_holes(self, f: _SpoolFile) -> None:
        """A chunk written early (memory pressure) was judged against a whole
        chunk because the file's end was not known yet. Now it is: a chunk whose
        received ranges cover everything up to the real end is complete."""
        for idx in list(f.holes):
            ranges, _want = f.holes[idx]
            want = max(0, min(self.chunk, f.final_size - idx * self.chunk))
            if want == 0 or (ranges and ranges[0][0] == 0 and ranges[0][1] >= want):
                del f.holes[idx]
            else:
                f.holes[idx] = (ranges, want)
        self._advance_final(f)

    def _sink_close(self, f: _SpoolFile) -> None:
        try:
            self._settle_holes(f)
        except BaseException as exc:
            f.error = f.error or exc
        finally:
            f.drained.set()

    def _finish_file(self, f: _SpoolFile) -> None:
        try:
            self._close_handles(f)
            if f.error is None:
                try:
                    current = os.path.getsize(f.path)
                except OSError:
                    current = -1
                if current != f.final_size:
                    os.truncate(f.path, f.final_size)
        except BaseException as e:
            if f.error is None:
                f.error = e
                logger.error(f"[SPOOL] close failed for {f.path.name}: {e}")

    def _relieve(self) -> None:
        """Writers are blocked on the RAM budget although the disk has caught
        up: the budget is held by chunks waiting behind an incomplete one.
        Write the oldest chunk of the hungriest file as it is (zeros where
        nothing arrived yet); late bytes are patched in when they come."""
        with self._cv:
            self._relief_pending = False
            if self._waiters == 0 or self._closed:
                return
            if self._ram + self.chunk <= self.budget:
                # Everything queued before this request has been written and
                # its RAM released: the waiters were only waiting for the
                # disk and are about to wake up. Nothing to force.
                self._cv.notify_all()
                return
        with self._files_lock:
            files = list(self._files.values())
        victim = None
        held = 0
        for f in files:
            n = len(f.chunks)
            if n > held and not f.closing:
                victim, held = f, n
        if victim is None:
            return
        with victim.lock:
            if victim.closing or not victim.chunks:
                return
            idx = victim.seal_idx
            c = victim.chunks.pop(idx, None)        # None: nothing received yet
            victim.seal_idx = idx + 1
            self.forced_flushes += 1
            self._enqueue_chunk(victim, idx, c)
            self._seal_ready(victim)
        with self._cv:
            # Still blocked once those are written? Look again then.
            if self._waiters and not self._relief_pending:
                self._relief_pending = True
                self._q.put(("relief",))

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind = item[0]
            try:
                if kind == "chunk":
                    self._sink_chunk(*item[1:])
                elif kind == "patch":
                    self._sink_patch(item[1], item[2], item[3])
                elif kind == "close":
                    self._sink_close(item[1])
                elif kind == "relief":
                    self._relieve()
            except BaseException as e:                    # the sink must survive anything
                logger.error(f"[SPOOL] sink error on {kind}: {e}")
