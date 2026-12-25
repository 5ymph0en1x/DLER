# src/core/unbuffered_writer.py
"""Windows unbuffered sequential file writer (FILE_FLAG_NO_BUFFERING).

Buffered writes to a slow HDD RAID0 crater (~120 MB/s) because the OS cache
manager drains dirty pages non-sequentially. Unbuffered large-sequential writes
hit ~295 MB/s. NO_BUFFERING requires every WriteFile length AND the file offset
to be a multiple of the volume sector size, except the final write may be short
if we then set the end-of-file. We accumulate into sector-aligned 64 MB blocks
and handle the final unaligned tail by re-opening the file buffered.
"""
from __future__ import annotations
import ctypes
import os
import zlib
from ctypes import wintypes
from pathlib import Path

GENERIC_WRITE = 0x40000000
CREATE_ALWAYS = 2
FILE_FLAG_NO_BUFFERING = 0x20000000
FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
FILE_FLAG_WRITE_THROUGH = 0x80000000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
# Without an explicit restype, ctypes defaults to signed c_int and truncates a
# 64-bit failure return (0xFFFFFFFFFFFFFFFF) to -1, which would match neither
# the `not h` nor the `h == INVALID_HANDLE_VALUE` guard -> the buffered fallback
# would never fire in a 64-bit process. Pin the return/arg types.
_kernel32.CreateFileW.restype = wintypes.HANDLE
_kernel32.WriteFile.restype = wintypes.BOOL


class UnbufferedWriter:
    def __init__(self, path, sector: int = 4096, block: int = 64 * 1024 * 1024,
                 write_through: bool = True):
        self.path = str(path)
        self.sector = sector
        self.block = block
        self.write_through = write_through
        self.bytes_written = 0
        self.buffered_fallback = False
        self._buf = bytearray()
        self._handle = None
        self._bf = None  # buffered fallback file object
        self._open()

    def _open(self) -> None:
        flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
        if self.write_through:
            # WRITE_THROUGH forces a platter commit per write — durable but can
            # throttle sequential HDD throughput. Off = let the disk cache/reorder.
            flags |= FILE_FLAG_WRITE_THROUGH
        h = _kernel32.CreateFileW(
            self.path, GENERIC_WRITE, 0, None, CREATE_ALWAYS, flags, None)
        # CreateFileW failure is INVALID_HANDLE_VALUE (0xFFFFFFFFFFFFFFFF). Accept
        # both the unsigned 64-bit form and the signed -1 form so the fallback
        # fires regardless of how ctypes surfaces the value.
        if not h or h == INVALID_HANDLE_VALUE or h == -1:
            self.buffered_fallback = True
            self._bf = open(self.path, "wb", buffering=1024 * 1024)
        else:
            self._handle = wintypes.HANDLE(h)

    def write(self, data: bytes) -> None:
        if not data:
            return
        if self.buffered_fallback:
            self._bf.write(data)
            self.bytes_written += len(data)
            return
        self._buf += data
        # flush all whole sector-aligned blocks
        flushable = (len(self._buf) // self.sector) * self.sector
        # cap each WriteFile at `block` for large sequential I/O
        off = 0
        while flushable - off >= self.block:
            self._write_aligned(bytes(self._buf[off:off + self.block]))
            off += self.block
        if off < flushable:
            self._write_aligned(bytes(self._buf[off:flushable]))
            off = flushable
        del self._buf[:off]

    def _write_aligned(self, chunk: bytes) -> None:
        written = wintypes.DWORD(0)
        ok = _kernel32.WriteFile(self._handle, chunk, len(chunk),
                                 ctypes.byref(written), None)
        if not ok or written.value != len(chunk):
            raise OSError(ctypes.get_last_error(),
                          f"WriteFile failed at offset {self.bytes_written}")
        self.bytes_written += written.value

    def close(self) -> None:
        if self.buffered_fallback:
            if self._bf:
                self._bf.close(); self._bf = None
            return
        if self._handle is None:
            return
        tail = bytes(self._buf)
        self._buf.clear()
        _kernel32.CloseHandle(self._handle)
        self._handle = None
        if tail:
            # NO_BUFFERING cannot write the sub-sector tail; append it buffered.
            with open(self.path, "r+b") as f:
                f.seek(self.bytes_written)
                f.write(tail)
            self.bytes_written += len(tail)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


FILE_BEGIN = 0
_kernel32.SetFilePointerEx.restype = wintypes.BOOL
_kernel32.SetEndOfFile.restype = wintypes.BOOL
_kernel32.CloseHandle.restype = wintypes.BOOL


# ---------------------------------------------------------------------------
# Request-size policy for "bulk" writers (extraction, demux, relocation)
# ---------------------------------------------------------------------------
# Measured with the scratch SSD array and the destination HDD array
# behind ONE AMD-RAID driver: the driver serves the two arrays one request at a
# time, so the size of each HDD request decides how long every SSD write waits.
#
#     HDD request   SSD scratch writes (need 1000 MB/s)   HDD throughput
#       64 MiB            250-300 MB/s                      215-240 MB/s
#       32 MiB               540 MB/s                          243 MB/s
#       16 MiB              1050 MB/s                          230 MB/s
#        8 MiB              1520 MB/s                          205 MB/s
#
# and alone the HDD array is as fast with 16 MiB requests (263 MB/s) as with
# 64 MiB ones (214-229 MB/s). So: 16 MiB normally, 8 MiB while a download is
# running. The buffer (`block`) stays large; only the WriteFile size changes.
BULK_REQUEST_IDLE = 16 * 1024 * 1024
BULK_REQUEST_CONTENDED = 8 * 1024 * 1024

BULK_REQUEST_PRESSURE = 4 * 1024 * 1024
_spool_pressure = False
_download_refs = 0
_download_refs_lock = __import__("threading").Lock()


def set_download_active(active: bool) -> None:
    """Tell the bulk writers of THIS process that a download is (no longer)
    writing its scratch files. Reference-counted; an extra release is ignored."""
    global _download_refs, _spool_pressure
    with _download_refs_lock:
        if active:
            _download_refs += 1
        elif _download_refs > 0:
            _download_refs -= 1
            if not _download_refs:
                _spool_pressure = False


def set_spool_pressure(percent: int) -> None:
    """Let scratch writes resume sooner when the busiest spool is filling up."""
    global _spool_pressure
    with _download_refs_lock:
        if not _download_refs or percent <= 60:
            _spool_pressure = False
        elif percent >= 80:
            _spool_pressure = True


def download_active() -> bool:
    return _download_refs > 0


class download_io:
    """``with download_io(): ...`` — bulk writers stay polite for the block."""

    def __enter__(self):
        set_download_active(True)
        return self

    def __exit__(self, exc_type, exc, tb):
        set_download_active(False)
        return False


def bulk_request_bytes() -> int:
    """Largest single WriteFile a bulk writer should issue right now."""
    if not _download_refs:
        return BULK_REQUEST_IDLE
    return BULK_REQUEST_PRESSURE if _spool_pressure else BULK_REQUEST_CONTENDED


class OverlappedWriter:
    """Sequential unbuffered file writer with the disk write on its own thread.

    The producer fills page-aligned, reusable blocks (anonymous mappings); a
    dedicated thread ``WriteFile``s each full block with FILE_FLAG_NO_BUFFERING.
    Two consequences, both measured on the HDD array this was written for:

    * the producer's work for the NEXT block (reading the source, CRC,
      decompression) overlaps the disk write of the current one instead of
      leaving the disk idle between two synchronous writes;
    * data goes source -> block -> disk: no ``bytes`` slices, no growing
      ``bytearray``, no re-copy per block.

    (151 MB/s -> 224 MB/s on the same disk versus the read_bytes / slice /
    ``UnbufferedWriter`` chain.)

    Single producer. ``write`` / ``write_from_address`` / ``fill_from`` block
    when the disk is ``depth`` blocks behind (back-pressure, bounded RAM:
    ``(depth + 1) * block``). A failed disk write is re-raised to the producer
    on its next call. Use as a context manager, or call ``close()`` on success
    and ``abort()`` on failure (``abort`` never raises and does not delete the
    file).
    """

    def __init__(self, path, block: int = 64 * 1024 * 1024, depth: int = 2,
                 write_through: bool = False, sector: int = 4096,
                 expected_size: int = 0, track_crc: bool = False,
                 request: int = 0, exclusive: bool = False):
        self.path = str(path)
        # Bytes per WriteFile: 0 = follow the bulk policy (see
        # bulk_request_bytes: small while a download is active); > 0 = fixed.
        self._request = max(0, (int(request) // sector) * sector)
        # Optional running CRC32 of everything accepted (zlib, ~10 GB/s): lets a
        # caller verify an archive CRC without a second pass over the data.
        self._track_crc = track_crc
        self._crc = 0
        self.sector = sector
        self.block = max(sector, (block // sector) * sector)
        self.depth = max(1, depth)
        self.write_through = write_through
        self.bytes_written = 0          # bytes accepted from the producer
        self.buffered_fallback = False

        self._handle = None
        self._bf = None                 # buffered fallback file object
        self._disk_off = 0              # bytes the unbuffered handle has written
        self._preallocated = False
        self._closed = False
        self._err = None                # first writer-side failure

        import mmap as _mmap
        import queue as _queue
        self._mmap = _mmap
        self._bufs = []                 # anonymous mappings (page-aligned blocks)
        self._cobjs = []                # ctypes views (hold the buffer export)
        self._addrs = []                # raw address of each block
        self._free = _queue.SimpleQueue()
        self._full = _queue.SimpleQueue()
        self._thread = None
        self._cur = -1
        self._mv = None
        self._fill = 0

        self._open(expected_size, exclusive)
        if not self.buffered_fallback:
            self._take_block()

    # -- setup ---------------------------------------------------------
    def _open(self, expected_size: int, exclusive: bool) -> None:
        CREATE_NEW = 1
        flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
        if self.write_through:
            flags |= FILE_FLAG_WRITE_THROUGH
        h = _kernel32.CreateFileW(
            self.path, GENERIC_WRITE, 0, None, CREATE_NEW if exclusive else CREATE_ALWAYS, flags, None)
        if not h or h == INVALID_HANDLE_VALUE or h == -1:
            self.buffered_fallback = True
            self._bf = open(self.path, "xb" if exclusive else "wb", buffering=1024 * 1024)
            return
        self._handle = wintypes.HANDLE(h)
        if expected_size and expected_size > self.block:
            # Reserve the whole extent up front: one contiguous allocation and
            # no per-write file-size update. Sequential writes from offset 0
            # advance the valid-data-length as they go, so nothing is zero-filled.
            size = -(-expected_size // self.sector) * self.sector
            if (_kernel32.SetFilePointerEx(self._handle, ctypes.c_longlong(size), None, FILE_BEGIN)
                    and _kernel32.SetEndOfFile(self._handle)):
                self._preallocated = True
            _kernel32.SetFilePointerEx(self._handle, ctypes.c_longlong(0), None, FILE_BEGIN)

    def _new_block(self) -> int:
        mm = self._mmap.mmap(-1, self.block)
        cobj = ctypes.c_char.from_buffer(mm)
        self._bufs.append(mm)
        self._cobjs.append(cobj)
        self._addrs.append(ctypes.addressof(cobj))
        return len(self._bufs) - 1

    def _take_block(self) -> None:
        """Make an empty block current: reuse a written one, allocate up to
        ``depth + 1`` blocks, otherwise wait for the disk (back-pressure)."""
        import queue as _queue
        idx = None
        try:
            idx = self._free.get_nowait()
        except _queue.Empty:
            if len(self._bufs) <= self.depth:
                idx = self._new_block()
        while idx is None:
            try:
                idx = self._free.get(timeout=0.5)
            except _queue.Empty:
                if self._thread is None or not self._thread.is_alive():
                    raise OSError("OverlappedWriter: writer thread is gone")
        if self._mv is not None:
            self._mv.release()
        self._cur = idx
        self._mv = memoryview(self._bufs[idx])
        self._fill = 0

    # -- writer thread ---------------------------------------------------
    def _write_block(self, idx: int, n: int) -> None:
        """Write ``n`` bytes (a sector multiple) of block ``idx`` as one or more
        WriteFile requests. The request size is re-read for every request, so a
        policy change (download started / finished) applies mid-block."""
        base = self._addrs[idx]
        written = wintypes.DWORD(0)
        off = 0
        while off < n:
            req = self._request or bulk_request_bytes()
            req = max(self.sector, (req // self.sector) * self.sector)
            take = min(req, n - off)
            ok = _kernel32.WriteFile(self._handle, ctypes.c_void_p(base + off),
                                     wintypes.DWORD(take), ctypes.byref(written), None)
            if not ok or written.value != take:
                raise OSError(ctypes.get_last_error(),
                              f"WriteFile failed at offset {self._disk_off} of {self.path}")
            self._disk_off += take
            off += take

    def _run(self) -> None:
        while True:
            item = self._full.get()
            if item is None:
                return
            idx, n = item
            if self._err is None:
                try:
                    self._write_block(idx, n)
                except BaseException as e:      # keep recycling blocks: the
                    self._err = e               # producer must never deadlock
            self._free.put(idx)

    def _raise_if_failed(self) -> None:
        if self._err is not None:
            raise self._err

    def _submit(self, n: int) -> None:
        """Hand the current block (``n`` bytes, a sector multiple) to the disk
        thread and move on to an empty one."""
        if self._thread is None:
            import threading
            self._thread = threading.Thread(
                target=self._run, name="overlapped-writer", daemon=True)
            self._thread.start()
        self._full.put((self._cur, n))
        self._take_block()
        self._raise_if_failed()

    # -- producer API ----------------------------------------------------
    @property
    def crc32(self) -> int:
        """CRC32 of all bytes accepted so far (only with ``track_crc=True``)."""
        return self._crc & 0xFFFFFFFF

    def write(self, data) -> None:
        """Append a bytes-like object."""
        if self._track_crc:
            self._crc = zlib.crc32(data, self._crc)
        if self.buffered_fallback:
            self._bf.write(data)
            self.bytes_written += len(data)
            return
        src = memoryview(data)
        if src.ndim != 1 or src.format != "B":
            src = src.cast("B")
        n = len(src)
        off = 0
        while off < n:
            take = min(self.block - self._fill, n - off)
            self._mv[self._fill:self._fill + take] = src[off:off + take]
            self._fill += take
            off += take
            if self._fill == self.block:
                self._submit(self.block)
        self.bytes_written += n

    def write_from_address(self, addr: int, n: int) -> None:
        """Append ``n`` bytes of raw memory at ``addr`` (e.g. a C callback's
        buffer) without creating a Python bytes object."""
        if n <= 0:
            return
        if self._track_crc:
            self._crc = zlib.crc32((ctypes.c_char * n).from_address(addr), self._crc)
        if self.buffered_fallback:
            self._bf.write(ctypes.string_at(addr, n))
            self.bytes_written += n
            return
        off = 0
        while off < n:
            take = min(self.block - self._fill, n - off)
            ctypes.memmove(self._addrs[self._cur] + self._fill, addr + off, take)
            self._fill += take
            off += take
            if self._fill == self.block:
                self._submit(self.block)
        self.bytes_written += n

    def fill_from(self, fileobj, limit: int = -1) -> int:
        """Read from ``fileobj`` (needs ``readinto``) straight into the current
        block; at most ``limit`` bytes when given. Returns the count read, 0 at
        EOF. One call performs one ``readinto``."""
        if limit == 0:
            return 0
        if self.buffered_fallback:
            want = self.block if limit < 0 else min(self.block, limit)
            data = fileobj.read(want)
            if data:
                if self._track_crc:
                    self._crc = zlib.crc32(data, self._crc)
                self._bf.write(data)
                self.bytes_written += len(data)
            return len(data)
        room = self.block - self._fill
        take = room if limit < 0 else min(room, limit)
        n = fileobj.readinto(self._mv[self._fill:self._fill + take])
        if not n:
            return 0
        if self._track_crc:
            self._crc = zlib.crc32(self._mv[self._fill:self._fill + n], self._crc)
        self._fill += n
        self.bytes_written += n
        if self._fill == self.block:
            self._submit(self.block)
        return n

    # -- teardown ----------------------------------------------------------
    def _stop_thread(self) -> None:
        t = self._thread
        if t is not None:
            self._full.put(None)
            t.join()
            self._thread = None

    def _release(self) -> None:
        if self._mv is not None:
            try:
                self._mv.release()
            except Exception:
                pass
            self._mv = None
        self._cobjs.clear()
        for mm in self._bufs:
            try:
                mm.close()
            except Exception:
                pass                     # still exported somewhere: GC frees it
        self._bufs.clear()
        self._addrs.clear()
        if self._handle is not None:
            _kernel32.CloseHandle(self._handle)
            self._handle = None
        if self._bf is not None:
            try:
                self._bf.close()
            finally:
                self._bf = None

    def close(self) -> None:
        """Flush everything and close. Raises if any disk write failed."""
        if self._closed:
            return
        self._closed = True
        if self.buffered_fallback:
            self._release()
            return
        tail = b""
        try:
            aligned = (self._fill // self.sector) * self.sector
            tail = bytes(self._mv[aligned:self._fill])
            if aligned and self._err is None:
                if self._thread is None:
                    self._write_block(self._cur, aligned)   # small file: no thread needed
                else:
                    self._full.put((self._cur, aligned))
            self._stop_thread()
            self._raise_if_failed()
        finally:
            self._stop_thread()
            self._release()
        if tail or self._preallocated:
            # NO_BUFFERING cannot write a sub-sector tail, and a preallocated
            # file may be longer than the data: finish through a buffered handle.
            with open(self.path, "r+b") as f:
                f.seek(self._disk_off)
                if tail:
                    f.write(tail)
                f.truncate()

    def abort(self) -> None:
        """Stop and release everything without flushing. Never raises; the
        (partial) file is left for the caller to delete."""
        self._closed = True
        try:
            self._stop_thread()
        except Exception:
            pass
        try:
            self._release()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def unbuffered_copy(src, dst, chunk: int = 64*1024*1024,
                    write_through: bool = True) -> int:
    """Copy src→dst using the unbuffered sequential writer (~295 MB/s to a slow
    HDD vs ~120 buffered). Returns bytes copied. Creates dst's parent dir.

    Single-threaded: reads a block from src, then writes it — the dest write
    stalls during each source read.  For a fast source + slow HDD dest, prefer
    overlapped_copy(), which hides the read behind the write.
    """
    from pathlib import Path
    src = Path(src); dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(src, "rb", buffering=chunk) as rf, \
            UnbufferedWriter(dst, write_through=write_through) as w:
        while True:
            b = rf.read(chunk)
            if not b:
                break
            w.write(b); total += len(b)
    return total


def overlapped_copy(src, dst, chunk: int = 64*1024*1024, depth: int = 3,
                    write_through: bool = True) -> int:
    """Copy src→dst overlapping the source read with the unbuffered dest write.

    The source is read straight into the OverlappedWriter's aligned blocks
    (``readinto``, no intermediate bytes) while its disk thread commits the
    previous block: the next read proceeds *while* the current block lands on
    the HDD, and nothing is copied twice in RAM.  ``chunk`` is the block size,
    ``depth`` the number of blocks in play.  Returns bytes copied.

    The source handle is closed before this returns, on success or failure, so
    the caller can always unlink the source afterwards.
    """
    from pathlib import Path
    src = Path(src); dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(src, "rb", buffering=0) as rf:
        try:
            size = os.fstat(rf.fileno()).st_size
        except OSError:
            size = 0
        w = OverlappedWriter(dst, block=chunk, depth=max(1, depth - 1),
                             write_through=write_through, expected_size=size)
        try:
            while True:
                n = w.fill_from(rf)
                if not n:
                    break
                total += n
            w.close()
        except BaseException:
            w.abort()
            raise
    return total
