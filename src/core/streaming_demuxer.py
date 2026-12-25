"""StreamingDemuxer — Tasks 4–5 of flux-tendu streaming extraction Plan 1.

Accepts RAR volumes in any order, writes ALL inner files (one or more) to
their own output files via UnbufferedWriter, and CRC-verifies each file when
its full unpacked_size bytes have been written.

Safety guarantees (the whole point of this module):
  - Any anomaly (unreadable volume number, parse error, truncated data,
    unexpected file name not in probe.files) triggers _abort(reason) which
    calls _cleanup() to close ALL writers AND unlink ALL partial output files,
    then calls on_abort.
  - File completion is detected by tracking bytes_remaining per inner file
    (starts at unpacked_size, decremented by each chunk written). When
    bytes_remaining reaches 0, CRC is verified. split_after is NOT used to
    detect file completion — it is a volume-spanning signal, not a file-end.
  - On finalize(), if any probe.files entry was not fully received, _fail()
    is called (delete all partials, on_abort, ok=False). CRC mismatch on any
    file triggers _fail() likewise.
  - On success, finalize() returns DemuxResult(ok=True, files_written=[...]).
"""
from __future__ import annotations

import mmap
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.core.ram_rar import parse_rar_volume_info, get_rar_volume_number
from src.core.unbuffered_writer import OverlappedWriter

# Head bytes read from a volume FILE to decide whether it is the first volume.
_HEAD_BYTES = 65536


@dataclass
class DemuxResult:
    """Result of a StreamingDemuxer.finalize() call."""
    ok: bool
    files_written: list = field(default_factory=list)
    reason: str = ""


class StreamingDemuxer:
    """State machine: buffer volumes by number, write contiguous prefix in order.

    Parameters
    ----------
    extract_dir : Path | str
        Directory where inner files will be written.
    probe : ProbeResult
        Result of ArchiveProbe.probe() on the first volume's head bytes.
        probe.files lists all expected inner files with names and CRC32s.
    on_abort : Callable[[str], None]
        Called with a reason string on any failure. All partial output files
        are deleted before the callback fires.
    """

    def __init__(
        self,
        extract_dir,
        probe,
        on_abort: Callable[[str], None],
        should_stop=None,
    ) -> None:
        self.extract_dir = Path(extract_dir)
        self.extract_dir.mkdir(parents=True, exist_ok=True)
        self.probe = probe
        self.on_abort = on_abort
        self.should_stop = should_stop

        # Build the set of expected inner-file names from probe
        self._expected_names: set[str] = {f.name for f in probe.files}

        # Per-file state keyed by inner-file name:
        #   _writers:         OverlappedWriter per file (created on first write);
        #                     it also keeps the running CRC32 of what it accepted
        #   _out_paths:       output Path per file (for cleanup)
        #   _bytes_remaining: bytes left until unpacked_size is reached
        # The expected whole-file CRC is NOT cached from probe vol0 — it is read
        # from each file's FINAL chunk at completion time (see _consume), because
        # RAR5 stores only a running per-part CRC and vol0 does not hold the
        # whole-file value.
        self._writers: dict[str, OverlappedWriter] = {}
        # Bytes handed to the destination writers so far (read by the interface
        # from another thread: a plain int, only ever increased here).
        self.bytes_written: int = 0
        self._out_paths: dict[str, Path] = {}
        self._bytes_remaining: dict[str, int] = {}
        self._done: set[str] = set()

        for f in probe.files:
            self._bytes_remaining[f.name] = f.unpacked_size

        # Volume buffer: volume_index -> volume not yet writable in order. A
        # volume is either its bytes (add_volume) or its on-disk path
        # (add_volume_path — nothing is loaded until it is its turn).
        self._pending: dict[int, object] = {}
        # The index of the FIRST volume (anchor). None until the leading volume
        # (the one whose first file entry does not continue a previous volume)
        # has been seen. Until then, out-of-order volumes are buffered.
        self._base: int | None = None
        # The next index to write. Set to the anchor index once seen, then
        # advanced by exactly +1. Callers MUST pass DENSE consecutive indices
        # (the StreamingRouter uses the .rNN/.partN number; the DrainController
        # assigns a dense 0-based ordinal across RAR volumes, skipping non-RAR
        # files). Strict +1 means a lagging middle volume is WAITED for, never
        # jumped — out-of-order delivery is buffered until the gap fills.
        self._next: int | None = None

        # Abort flag: once set, all further add_volume calls are no-ops
        self._aborted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_volume(self, volume_bytes: bytes, volume_index: int | None = None) -> None:
        """Accept a RAR volume (any order). Idempotent per volume index.

        Parameters
        ----------
        volume_bytes : bytes
            The full volume bytes.
        volume_index : int | None
            Explicit ordering key (the NZB file index, or the .rNN / .partN
            number parsed from the filename). REQUIRED for RAR4 multivolume:
            RAR4 stores no per-volume ordinal in its headers, so without an
            explicit index ordering is impossible and the demuxer aborts to the
            safe fallback. When ``None``, the legacy header-derived ordinal
            (``get_rar_volume_number``) is used — valid only for RAR5 and
            single-volume archives whose headers carry a usable number.

        The volume is buffered by its index; the contiguous prefix starting at
        the first volume (``self._base``) is then written in order.
        """
        if self._aborted:
            return

        if volume_index is None:
            vn = get_rar_volume_number(volume_bytes)
            if vn < 0:
                self._abort("volume number unreadable")
                return
        else:
            vn = volume_index

        # Idempotent: ignore duplicates and volumes already written/passed.
        if vn in self._pending or (self._next is not None and vn < self._next):
            return

        # Anchor the write sequence at the first volume the moment we see it.
        # "First" = its leading file entry does not continue from a previous
        # volume (split_before == False) — derivable from headers for BOTH RAR
        # formats, unlike a numeric ordinal.
        if self._base is None and self._is_first_volume(volume_bytes):
            self._base = vn
            self._next = vn

        self._pending[vn] = volume_bytes
        if self._next is not None:
            self._drain()

    def add_volume_path(self, path, volume_index: int) -> None:
        """Accept a RAR volume by its on-disk PATH (any order).

        Same ordering contract as :meth:`add_volume`, but the volume is never
        loaded into memory: when its turn comes, its headers are parsed through
        a read-only mapping and its data area is streamed from the file straight
        into the destination writer's blocks. ``volume_index`` is required (the
        caller's dense ordinal).
        """
        if self._aborted:
            return
        vn = volume_index
        if vn in self._pending or (self._next is not None and vn < self._next):
            return
        path = Path(os.fspath(path))
        if self._base is None:
            try:
                with open(path, "rb") as fh:
                    head = fh.read(_HEAD_BYTES)
            except OSError as exc:
                self._abort(f"read error: {exc}")
                return
            if self._is_first_volume(head):
                self._base = vn
                self._next = vn
        self._pending[vn] = path
        if self._next is not None:
            self._drain()

    @staticmethod
    def _is_first_volume(volume_bytes: bytes) -> bool:
        """True iff this volume's leading file entry starts fresh (not a
        continuation). Matches ``is_first_rar_volume`` without needing an ordinal."""
        try:
            info = parse_rar_volume_info(volume_bytes)
        except Exception:
            return False
        return bool(info.files) and not info.files[0].split_before

    def finalize(self) -> DemuxResult:
        """Close all writers, verify all CRCs, return DemuxResult.

        Requires all probe.files entries to have been fully written.
        On any missing file or CRC mismatch: _fail() (delete all partials,
        call on_abort, return ok=False).
        On success: return DemuxResult(ok=True, files_written=[...]).
        """
        if self._aborted:
            return DemuxResult(False, reason="aborted")

        if not self._writers and not self._done:
            return self._fail("no data written")

        # Every expected file must have completed (bytes_remaining == 0) — a
        # completed file's writer is already closed and CRC-verified. Anything
        # still open here is incomplete: _fail() aborts those writers and
        # deletes the partial outputs.
        missing = self._expected_names - self._done
        if missing:
            return self._fail(f"incomplete files: {sorted(missing)}")

        out_paths = [self._out_paths[n] for n in sorted(self._out_paths)]
        return DemuxResult(True, files_written=out_paths)

    def abort(self, reason: str) -> None:
        """Public: abort, delete partial outputs, fire on_abort. Idempotent."""
        if not self._aborted:
            self._abort(reason)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _drain(self) -> None:
        """Write the contiguous run of buffered volumes from ``self._next``.

        Strict +1: only the exact next index is written, so a not-yet-arrived
        middle volume is waited for (its later siblings stay buffered) instead of
        being jumped. Callers feed dense consecutive indices, so there is no
        permanent gap to stall on; a genuinely missing volume leaves the file
        incomplete at finalize() and the caller falls back.
        """
        while self._next in self._pending and not self._aborted:
            volume = self._pending.pop(self._next)
            self._consume(volume)
            if not self._aborted:
                self._next += 1

    def _consume(self, volume) -> None:
        """Parse one volume (bytes or on-disk path) and write each of its inner
        file entries in order.

        For each file entry in the volume:
          1. Verify the name is expected (abort if not).
          2. Open or reuse the per-file OverlappedWriter.
          3. Send min(bytes_remaining, packed_size) bytes of the data area to
             the writer — a memoryview for in-memory volumes, a direct
             file -> writer-block ``readinto`` for on-disk ones (no copy of the
             volume is ever made).
          4. When bytes_remaining reaches 0: verify CRC, close writer, mark done.

        Any read / write / structural error aborts (partial outputs deleted) so
        the caller falls back to the regular extractor.
        """
        fh = None
        try:
            if isinstance(volume, (bytes, bytearray, memoryview)):
                view = memoryview(volume)
                size = len(view)
                try:
                    info = parse_rar_volume_info(volume)
                except Exception as exc:
                    self._abort(f"parse error: {exc}")
                    return
            else:
                view = None
                try:
                    fh = open(volume, "rb", buffering=0)
                    size = os.fstat(fh.fileno()).st_size
                    if size <= 0:
                        raise OSError("empty volume")
                    # Headers are scattered (one before each data area): parse
                    # through a read-only mapping so only header pages are touched.
                    with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                        info = parse_rar_volume_info(mm)
                except Exception as exc:
                    self._abort(f"parse error: {exc}")
                    return

            for entry in info.files:
                if self._aborted:
                    return

                # Reject any file name not in the probe (unexpected structure)
                if entry.name not in self._expected_names:
                    self._abort(
                        f"unexpected file entry '{entry.name}' not in probe.files"
                    )
                    return

                # Skip already-completed files (can appear in subsequent volumes
                # with split_before=True but we've already written all their bytes)
                if entry.name in self._done:
                    continue

                # The whole data area of this entry must be present in the volume.
                available = max(0, min(entry.packed_size, size - entry.data_offset))
                if available != entry.packed_size:
                    self._abort(
                        f"truncated volume data for '{entry.name}': "
                        f"expected {entry.packed_size} bytes, got {available}"
                    )
                    return

                # Open the writer on first write for this file
                writer = self._writers.get(entry.name)
                if writer is None:
                    # If the archive carries no CRC32 for this file (e.g. a RAR5
                    # -htb / BLAKE2-only archive), the demuxer cannot verify
                    # integrity. Refuse on the FIRST chunk — before writing anything —
                    # so the existing post-download extractor (which CAN check BLAKE2)
                    # handles it. Never write unverifiable data and claim success.
                    if not entry.has_crc:
                        self._abort(
                            f"'{entry.name}' has no CRC32 field (BLAKE2-only?); "
                            f"cannot verify — falling back"
                        )
                        return
                    out_path = self.extract_dir / entry.name
                    try:
                        writer = OverlappedWriter(
                            out_path, expected_size=self._bytes_remaining[entry.name],
                            track_crc=True, exclusive=True)
                    except OSError as exc:
                        self._abort(f"cannot create '{entry.name}': {exc}")
                        return
                    self._out_paths[entry.name] = out_path
                    self._writers[entry.name] = writer

                # Only write up to bytes_remaining (handles split volumes where
                # packed_size in a continuation volume may equal full unpacked_size
                # but we only need the remaining bytes)
                to_write = min(self._bytes_remaining[entry.name], entry.packed_size)
                try:
                    if view is not None:
                        writer.write(view[entry.data_offset: entry.data_offset + to_write])
                        self.bytes_written += to_write
                    else:
                        fh.seek(entry.data_offset)
                        left = to_write
                        while left:
                            if self.should_stop and self.should_stop():
                                self._abort("download cancelled or damaged volume")
                                return
                            n = writer.fill_from(fh, left)
                            if not n:
                                self._abort(
                                    f"truncated volume data for '{entry.name}': "
                                    f"{left} byte(s) short")
                                return
                            left -= n
                            self.bytes_written += n
                except OSError as exc:
                    self._abort(f"I/O error on '{entry.name}': {exc}")
                    return
                self._bytes_remaining[entry.name] -= to_write

                # File complete when bytes_remaining reaches 0
                if self._bytes_remaining[entry.name] == 0:
                    got_crc = writer.crc32
                    # The authoritative CRC is the one on the FINAL chunk (the entry we
                    # just finished on, split_after=False). RAR4 repeats the whole-file
                    # CRC in every volume, but RAR5 stores a *running* CRC per part —
                    # only the last part carries the whole-file value. Taking it from
                    # probe vol0 would wrongly compare against part 1's running CRC.
                    exp_crc = entry.crc32 & 0xFFFFFFFF
                    if got_crc != exp_crc:
                        self._abort(
                            f"CRC mismatch for '{entry.name}': "
                            f"got {got_crc:#010x}, expected {exp_crc:#010x}"
                        )
                        return
                    # CRC ok — flush and close this file's writer. A failure here
                    # is a real write error (disk full...): the file is NOT good.
                    try:
                        writer.close()
                    except Exception as exc:
                        self._abort(f"write failed for '{entry.name}': {exc}")
                        return
                    del self._writers[entry.name]
                    self._done.add(entry.name)
        finally:
            if fh is not None:
                fh.close()

    def _abort(self, reason: str) -> None:
        """Set aborted flag, delete all partial outputs, call on_abort callback."""
        self._aborted = True
        self._cleanup()
        self.on_abort(reason)

    def _fail(self, reason: str) -> DemuxResult:
        """Clean up all partial outputs, call on_abort, return failed DemuxResult.

        Used for finalize()-time failures (missing files, no data written).
        """
        self._cleanup()
        self.on_abort(reason)
        return DemuxResult(False, reason=reason)

    def _cleanup(self) -> None:
        """Abort all open writers and delete ALL partial output files."""
        for name, writer in list(self._writers.items()):
            writer.abort()          # never raises; releases the file handle
        self._writers.clear()

        for name, path in self._out_paths.items():
            if path.exists():
                try:
                    path.unlink()
                except Exception:
                    pass
