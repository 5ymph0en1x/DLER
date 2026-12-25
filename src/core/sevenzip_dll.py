"""Extraction through 7z.dll with the archive READ and the files WRITTEN by
this program.

``7z.exe`` wants the whole archive on disk before it starts. The DLL does not:
it reads the archive through an ``IInStream`` the caller implements, and asks
for exactly the bytes it needs. Give it a stream whose ``Read`` waits until
the requested bytes have been downloaded, and a 7z set is extracted WHILE it
downloads (see ``overlapped_7z``): the DLL reads the 32-byte header at the
start, the file table at the END of the set, then the packed data from the
front, in order.

What the DLL does: container parsing, decryption (the password is asked
through ``ICryptoGetTextPassword``), decompression, and the CRC check of every
file (reported by ``SetOperationResult``). What this module does: the COM
plumbing, and writing each file (``OverlappedWriter`` for the large ones).

Safety contract, as for the other extractors: the source is only read; on ANY
failure everything this run created is removed.

COM in ctypes, deliberately minimal: each object is one vtable; QueryInterface
answers the interfaces it implements and E_NOINTERFACE for the rest (7-Zip
probes for optional ones); reference counts are returned but the objects live
as long as the Python extractor that owns them.
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .unbuffered_writer import OverlappedWriter
from .unrar_extract import UnrarResult, _long_path, _safe_relative

logger = logging.getLogger(__name__)

MIB = 1024 * 1024
HRESULT = ctypes.c_long
S_OK = 0
S_FALSE = 1
E_NOINTERFACE = ctypes.c_long(0x80004002).value
E_ABORT = ctypes.c_long(0x80004004).value
E_FAIL = ctypes.c_long(0x80004005).value

VT_EMPTY, VT_BSTR, VT_BOOL, VT_UI4, VT_UI8, VT_FILETIME = 0, 8, 11, 19, 21, 64
kpidPath, kpidIsDir, kpidSize, kpidMTime = 3, 6, 7, 12
ASK_EXTRACT = 0
RESULT_OK = 0
_RESULT_NAMES = {1: "unsupported method", 2: "data error", 3: "CRC error", 4: "unavailable data",
                 5: "unexpected end of data", 6: "data after the end", 7: "not an archive",
                 8: "headers error", 9: "wrong password"}


def _guid(group: int, ident: int) -> bytes:
    """{23170F69-40C1-278A-0000-00gg00ii0000} as the 16 bytes of a GUID."""
    return (bytes.fromhex("690F1723C1408A27") + bytes([0, 0, 0, group, 0, ident, 0, 0]))


IID_IUnknown = bytes.fromhex("0000000000000000C000000000000046")
IID_ISequentialInStream = _guid(3, 1)
IID_ISequentialOutStream = _guid(3, 2)
IID_IInStream = _guid(3, 3)
IID_ICryptoGetTextPassword = _guid(5, 0x10)
IID_IArchiveOpenCallback = _guid(6, 0x10)
IID_IArchiveExtractCallback = _guid(6, 0x20)
IID_IInArchive = _guid(6, 0x60)
IID_IProgress = _guid(0, 5)
# {23170F69-40C1-278A-1000-000110070000}: the 7z format handler
CLSID_7z = bytes.fromhex("690F1723C1408A27") + bytes([0x10, 0, 0, 1, 0x10, 7, 0, 0])


class PROPVARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                ("r3", ctypes.c_ushort), ("data", ctypes.c_ulonglong), ("data2", ctypes.c_ulonglong)]


_PV = ctypes.c_void_p
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_QI = ctypes.WINFUNCTYPE(HRESULT, _PV, _PV, ctypes.POINTER(_PV))
_REF = ctypes.WINFUNCTYPE(ctypes.c_ulong, _PV)


class _ComObject:
    """One COM interface implemented by Python callables."""

    def __init__(self, iids, methods, extra: Optional[Dict[bytes, "_ComObject"]] = None):
        self._iids = set(iids) | {IID_IUnknown}
        self._extra = extra or {}
        self._refs = 1
        self._funcs = [_QI(self._query), _REF(self._addref), _REF(self._release)]
        self._funcs += [ftype(fn) for ftype, fn in methods]
        self._vtbl = (_PV * len(self._funcs))(*[ctypes.cast(f, _PV) for f in self._funcs])
        self._obj = _PV(ctypes.addressof(self._vtbl))
        self.ptr = ctypes.addressof(self._obj)

    def _query(self, _this, riid, out):
        try:
            iid = ctypes.string_at(riid, 16)
            if iid in self._iids:
                out[0] = self.ptr
                self._refs += 1
                return S_OK
            other = self._extra.get(iid)
            if other is not None:
                out[0] = other.ptr
                other._refs += 1
                return S_OK
            out[0] = None
        except Exception:
            pass
        return E_NOINTERFACE

    def _addref(self, _this):
        self._refs += 1
        return self._refs

    def _release(self, _this):
        self._refs = max(0, self._refs - 1)
        return self._refs


_dll_lock = threading.Lock()
_dlls: Dict[str, object] = {}


def _load(dll_path) -> Optional[object]:
    key = str(dll_path)
    with _dll_lock:
        if key not in _dlls:
            try:
                dll = ctypes.WinDLL(key)
                dll.CreateObject.argtypes = [_PV, _PV, ctypes.POINTER(_PV)]
                dll.CreateObject.restype = HRESULT
                _dlls[key] = dll
            except (OSError, AttributeError) as e:
                logger.debug("7z.dll not usable (%s): %s", key, e)
                _dlls[key] = None
        return _dlls[key]


def available(dll_path) -> bool:
    return os.name == "nt" and bool(dll_path) and Path(dll_path).exists() and _load(dll_path) is not None


class FileSource:
    """The simplest source: one archive file that is entirely there."""

    def __init__(self, path):
        self._f = open(path, "rb", buffering=0)
        self.size = os.fstat(self._f.fileno()).st_size

    def read_at(self, pos: int, n: int) -> bytes:
        self._f.seek(pos)
        return self._f.read(n)

    def close(self) -> None:
        self._f.close()


class SourceAborted(Exception):
    """Raised by a source's ``read_at`` when the bytes will never come."""


class SevenZipDllExtractor:
    """Extract the 7z archive behind ``source`` into ``dest_dir``.

    source : object with ``size`` (bytes of the whole archive) and
        ``read_at(pos, n) -> bytes`` (at most ``n`` bytes, b"" only at the end;
        it may BLOCK until the bytes exist, and raise ``SourceAborted``).
    stop_flag : callable -> bool, polled as data flows; True aborts.
    on_progress : callable(bytes_written, current_name), throttled (~4 Hz).
    """

    def __init__(self, dll_path, source, dest_dir, password: Optional[str] = None,
                 stop_flag: Optional[Callable[[], bool]] = None,
                 on_progress: Optional[Callable[[int, str], None]] = None,
                 big_file_threshold: int = 16 * MIB, block: int = 64 * MIB, protect_existing: bool = False):
        self.protect_existing = protect_existing
        self.dll_path = str(dll_path)
        self.source = source
        self.dest_dir = Path(dest_dir)
        self.password = password or ""
        self.stop_flag = stop_flag
        self.on_progress = on_progress
        self.big_file_threshold = big_file_threshold
        self.block = block
        self.unpacked_total = 0          # exact once the file table has been read

        self._pos = 0
        self._bytes = 0
        self._last_progress = 0.0
        self._items: List[Tuple[str, bool, int, int]] = []     # path, is_dir, size, mtime_ns
        self._writer: Optional[OverlappedWriter] = None
        self._plain = None
        self._target: Optional[Path] = None
        self._name = ""
        self._mtime = 0
        self._files: List[Path] = []
        self._dated: List[Tuple[Path, int]] = []
        self._created_files: List[Path] = []
        self._created_dirs: List[Path] = []
        self._error = ""
        self._cancelled = False
        self._asked_password = False
        self._bstrs: List[int] = []

    # ------------------------------------------------------------------ COM side
    def _stopping(self) -> bool:
        return bool(self.stop_flag and self.stop_flag())

    def _fail(self, text: str) -> int:
        if not self._error:
            self._error = text
        return E_FAIL

    def _in_read(self, _this, data, size, processed):
        try:
            if processed:
                processed[0] = 0
            if self._stopping():
                self._cancelled = True
                return E_ABORT
            chunk = self.source.read_at(self._pos, int(size)) if size else b""
            n = len(chunk)
            if n:
                ctypes.memmove(data, chunk, n)
                self._pos += n
            if processed:
                processed[0] = n
            return S_OK
        except SourceAborted as e:
            self._cancelled = self._cancelled or self._stopping()
            self._fail(str(e) or "the archive data never arrived")
            return E_ABORT
        except Exception as e:
            return self._fail(f"read failed: {e}")

    def _in_seek(self, _this, offset, origin, new_pos):
        try:
            base = (0, self._pos, self.source.size)[origin] if origin in (0, 1, 2) else None
            if base is None or base + offset < 0:
                return E_FAIL
            self._pos = base + offset
            if new_pos:
                new_pos[0] = self._pos
            return S_OK
        except Exception as e:
            return self._fail(f"seek failed: {e}")

    def _get_password(self, _this, out):
        try:
            self._asked_password = True
            alloc = ctypes.windll.oleaut32.SysAllocString
            alloc.restype = _PV              # a pointer: the default int would cut it to 32 bits
            alloc.argtypes = [ctypes.c_wchar_p]
            out[0] = alloc(self.password)    # the caller frees it
            return S_OK
        except Exception as e:
            return self._fail(f"password: {e}")

    def _progress(self, force: bool = False) -> None:
        cb = self.on_progress
        if cb is None:
            return
        now = time.monotonic()
        if force or now - self._last_progress >= 0.25:
            self._last_progress = now
            try:
                cb(self._bytes, self._name)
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

    def _get_stream(self, _this, index, out, ask_mode):
        try:
            out[0] = None
            if ask_mode != ASK_EXTRACT:
                return S_OK
            if self._stopping():
                self._cancelled = True
                return E_ABORT
            path, is_dir, size, mtime = self._items[index]
            rel = _safe_relative(path)
            if rel is None:
                if is_dir or size == 0:
                    return S_OK
                return self._fail(f"unusable path in the archive: {path!r}")
            target = self.dest_dir / rel
            if is_dir:
                if not target.exists():
                    self._make_parent(target / "x")
                self._dated.append((target, mtime))
                return S_OK
            self._make_parent(target)
            self._target, self._name, self._mtime = target, path, mtime
            if size >= self.big_file_threshold:
                self._writer = OverlappedWriter(_long_path(target), block=self.block,
                                                expected_size=size, exclusive=self.protect_existing)
            else:
                self._plain = open(_long_path(target), "xb" if self.protect_existing else "wb")
            self._created_files.append(target)
            out[0] = self._out.ptr
            return S_OK
        except Exception as e:
            return self._fail(f"cannot create {self._items[index][0] if index < len(self._items) else index}: {e}")

    def _out_write(self, _this, data, size, processed):
        try:
            if self._stopping():
                self._cancelled = True
                return E_ABORT
            if size:
                if self._writer is not None:
                    self._writer.write_from_address(data, size)
                elif self._plain is not None:
                    self._plain.write(ctypes.string_at(data, size))
                self._bytes += size
            if processed:
                processed[0] = size
            self._progress()
            return S_OK
        except Exception as e:
            return self._fail(f"write failed on {self._name}: {e}")

    def _set_result(self, _this, result):
        try:
            target = self._target
            self._target = None
            if result != RESULT_OK:
                self._close_output(ok=False)
                self._fail(f"{_RESULT_NAMES.get(result, f'error {result}')} on {self._name or 'the archive'}")
                return E_ABORT               # no point in unpacking the rest
            self._close_output(ok=True)
            if target is not None:
                self._files.append(target)
                self._dated.append((target, self._mtime))
            return S_OK
        except Exception as e:
            self._close_output(ok=False)
            return self._fail(f"cannot finish {self._name}: {e}")

    # ------------------------------------------------------------------ driver
    def _cleanup(self) -> None:
        try:
            self._close_output(ok=False)
        except Exception:
            pass
        for p in reversed(self._created_files):
            try:
                os.unlink(_long_path(p))
            except OSError:
                pass
        for d in reversed(self._created_dirs):
            try:
                os.rmdir(_long_path(d))
            except OSError:
                pass
        self._created_files, self._created_dirs = [], []

    def _result(self, ok: bool, reason: str = "") -> UnrarResult:
        if ok:
            return UnrarResult(True, files=list(self._files), bytes_written=self._bytes)
        self._cleanup()
        cancelled = self._cancelled or self._stopping()
        wrong = (not cancelled) and "wrong password" in (reason or "").lower()
        return UnrarResult(False, reason=reason or "failed", cancelled=cancelled, need_password=wrong)

    def _read_items(self, archive, vt) -> None:
        get_count = ctypes.WINFUNCTYPE(HRESULT, _PV, _U32P)(vt[5])
        get_prop = ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.POINTER(PROPVARIANT))(vt[6])
        n = ctypes.c_uint32()
        if get_count(archive, ctypes.byref(n)) != S_OK:
            raise OSError("GetNumberOfItems failed")
        free = ctypes.windll.oleaut32.SysFreeString
        free.argtypes = [_PV]

        def prop(i: int, pid: int) -> PROPVARIANT:
            pv = PROPVARIANT()
            if get_prop(archive, i, pid, ctypes.byref(pv)) != S_OK:
                pv.vt = VT_EMPTY
            return pv

        for i in range(n.value):
            pv = prop(i, kpidPath)
            path = ""
            if pv.vt == VT_BSTR and pv.data:
                path = ctypes.wstring_at(pv.data)
                free(pv.data)
            pv = prop(i, kpidIsDir)
            is_dir = pv.vt == VT_BOOL and (pv.data & 0xFFFF) != 0
            pv = prop(i, kpidSize)
            size = int(pv.data) if pv.vt == VT_UI8 else (int(pv.data & 0xFFFFFFFF) if pv.vt == VT_UI4 else 0)
            pv = prop(i, kpidMTime)
            mtime = (int(pv.data) - 116444736000000000) * 100 if pv.vt == VT_FILETIME and pv.data else 0
            self._items.append((path or f"file_{i}", is_dir, 0 if is_dir else size, max(0, mtime)))
        self.unpacked_total = sum(s for _p, d, s, _m in self._items if not d)

    def run(self) -> UnrarResult:
        dll = _load(self.dll_path)
        if dll is None:
            return UnrarResult(False, reason="7z.dll not available")

        password = _ComObject([IID_ICryptoGetTextPassword], [
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.POINTER(_PV)), self._get_password)])
        in_stream = _ComObject([IID_ISequentialInStream, IID_IInStream], [
            (ctypes.WINFUNCTYPE(HRESULT, _PV, _PV, ctypes.c_uint32, _U32P), self._in_read),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_int64, ctypes.c_uint32, _U64P), self._in_seek)])
        open_cb = _ComObject([IID_IArchiveOpenCallback], [
            (ctypes.WINFUNCTYPE(HRESULT, _PV, _U64P, _U64P), lambda *_a: S_OK),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, _U64P, _U64P), lambda *_a: S_OK)],
            extra={IID_ICryptoGetTextPassword: password})
        self._out = _ComObject([IID_ISequentialOutStream], [
            (ctypes.WINFUNCTYPE(HRESULT, _PV, _PV, ctypes.c_uint32, _U32P), self._out_write)])
        extract_cb = _ComObject([IID_IArchiveExtractCallback, IID_IProgress], [
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_uint64), lambda *_a: S_OK),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, _U64P), lambda *_a: S_OK),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_uint32, ctypes.POINTER(_PV), ctypes.c_int32),
             self._get_stream),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_int32), lambda *_a: S_OK),
            (ctypes.WINFUNCTYPE(HRESULT, _PV, ctypes.c_int32), self._set_result)],
            extra={IID_ICryptoGetTextPassword: password})

        archive = _PV()
        clsid = (ctypes.c_char * 16).from_buffer_copy(CLSID_7z)
        iid = (ctypes.c_char * 16).from_buffer_copy(IID_IInArchive)
        if dll.CreateObject(ctypes.byref(clsid), ctypes.byref(iid), ctypes.byref(archive)) != S_OK \
                or not archive:
            return UnrarResult(False, reason="7z.dll: no 7z handler")
        vt = ctypes.cast(ctypes.cast(archive, ctypes.POINTER(_PV))[0], ctypes.POINTER(_PV))
        release = _REF(vt[2])
        do_open = ctypes.WINFUNCTYPE(HRESULT, _PV, _PV, _U64P, _PV)(vt[3])
        do_close = ctypes.WINFUNCTYPE(HRESULT, _PV)(vt[4])
        do_extract = ctypes.WINFUNCTYPE(HRESULT, _PV, _PV, ctypes.c_uint32, ctypes.c_int32, _PV)(vt[7])
        opened = False
        try:
            hr = do_open(archive, in_stream.ptr, ctypes.byref(ctypes.c_uint64(0)), open_cb.ptr)
            if hr != S_OK:
                if self._cancelled or self._stopping():
                    return self._result(False, "cancelled")
                if self._error:
                    return self._result(False, self._error)
                if self._asked_password:
                    return self._result(False, "Wrong password")
                return self._result(False, "not a 7z archive, or its headers are damaged")
            opened = True
            self._read_items(archive, vt)
            self.dest_dir.mkdir(parents=True, exist_ok=True)
            hr = do_extract(archive, None, 0xFFFFFFFF, 0, extract_cb.ptr)
            if hr != S_OK or self._error:
                return self._result(False, self._error or f"7z.dll extract error 0x{hr & 0xFFFFFFFF:08X}")
            for target, mtime_ns in reversed(self._dated):
                if mtime_ns > 0:
                    try:
                        os.utime(_long_path(target), ns=(mtime_ns, mtime_ns))
                    except OSError:
                        pass
            self._progress(force=True)
            return self._result(True)
        except Exception as e:
            return self._result(False, f"{type(e).__name__}: {e}")
        finally:
            try:
                if opened:
                    do_close(archive)
                release(archive)
            except Exception:
                pass
