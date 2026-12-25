"""Read a stored single-file RAR while its volumes arrive.

When filenames identify a complete set, buffer by logical volume number.
Opaque sets use the original NZB indices with a contiguous frontier.

State transitions
-----------------
  not engaged, not disengaged  →  probing buffered volumes for a usable first volume
  engaged=True                 →  first volume found; demuxer constructed; replay done
  disengaged=True              →  structural reason to abort streaming (compressed /
                                  multi-file / non-RAR first volume); caller falls back

Non-disqualifying cases (keep waiting)
---------------------------------------
  - Volume whose probe.reason contains "no file header" — it is not the
    first volume of the split set; the real first volume will arrive later.
  - Volume that is NOT a RAR file (par2, nfo, sfv, etc.) — silently ignored;
    these are tracked in _ignored and never probed or fed to the demuxer.

CRITICAL INVARIANT (Task 2):
  Neither finish() nor any DrainController method ever unlinks (deletes) a
  volume path.  The fallback path needs the complete set intact.  The demuxer
  may delete its own partial output on abort — that is the demuxer's job,
  not the controller's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import logging
import os

from src.core.archive_probe import ArchiveProbe
from src.core.streaming_demuxer import StreamingDemuxer
from src.core.ram_rar import is_first_rar_volume

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RAR signature helpers
# ---------------------------------------------------------------------------

def _is_rar_volume(head: bytes) -> bool:
    """Return True if *head* starts with the RAR magic signature.

    The 6-byte prefix b"Rar!\\x1a\\x07" is common to both RAR4
    (b"Rar!\\x1a\\x07\\x00") and RAR5 (b"Rar!\\x1a\\x07\\x01\\x00"),
    so it matches either format.
    """
    return head[:6] == b"Rar!\x1a\x07"


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class DrainResult:
    """Return value of DrainController.finish()."""
    engaged: bool
    ok: bool
    reason: str
    files_written: list = field(default_factory=list)

# How many bytes of each volume to hand to ArchiveProbe (64 KB is ample).
_HEAD_SIZE = 65536


def _read_head(path, n: int) -> bytes:
    """Read at most ``n`` head bytes of a volume WITHOUT loading the whole
    file. Probing runs while the download is writing at full speed — a
    full-volume read per poll competes with the writer for disk bandwidth and
    destabilizes throughput. The single full read happens at feed time only."""
    with path.open("rb") as fh:
        return fh.read(n)


class DrainController:
    """Passive state machine: buffer tag-completed volumes, bootstrap demuxer.

    Parameters
    ----------
    extract_dir : Path | str
        Directory where the inner file(s) will be written.
    password : str | None
        RAR password (passed through to ArchiveProbe; reserved for Plan 2).
    """

    def __init__(self, extract_dir, password: str | None = None, *,
                 volume_order=None, should_stop=None) -> None:
        self.volume_order = volume_order
        self.should_stop = should_stop
        self._unprobed = set()
        self.extract_dir = Path(extract_dir)
        self.password = password

        # Public state flags
        self.engaged: bool = False
        self.disengaged: bool = False

        # Internal state
        self.aborted: bool = False
        self._demuxer: StreamingDemuxer | None = None

        # Buffer: index → Path for all volumes seen so far (dedup by index)
        self._buffer: dict[int, Path] = {}
        # Indices already fed to the demuxer
        self._fed: set[int] = set()
        # Indices confirmed as non-RAR (par2, nfo, sfv, …) — silently ignored
        # forever; never probed, never fed.
        self._ignored: set[int] = set()
        # Stop on the first gap, even if later volumes are already closed.
        # The demuxer receives dense ordinals with companions filtered out.
        self._frontier: int | None = None
        self._rar_seq: int = 0
        # Human-readable reason the controller disengaged (compressed / multi-file
        # / encrypted) — surfaced in the DrainResult + the GUI log so a disengage
        # is self-explanatory instead of the generic "no first volume".
        self._disengage_reason: str = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def poll(self, completed_indices: set[int], index_to_path: dict[int, Path]) -> None:
        """Notify the controller of newly-tagged volume indices.

        Parameters
        ----------
        completed_indices : set[int]
            Newly closed NZB indices. Cumulative notifications also work.
        index_to_path : dict[int, Path]
            Map from index to the on-disk path of the volume file.
        """
        if self.aborted or self.disengaged:
            return

        # Absorb new indices into the buffer (dedup by index).
        for idx in completed_indices:
            number = self.volume_order.get(idx) if self.volume_order is not None else idx
            if number is not None and number not in self._buffer and idx in index_to_path:
                self._buffer[number] = index_to_path[idx]
                if not self.engaged and (self.volume_order is None or number == 0):
                    self._unprobed.add(number)

        if not self.engaged:
            self._bootstrap()
        else:
            # Already engaged: advance the contiguous feed walk over any newly
            # arrived volumes.
            self._drain_feed()

    # ------------------------------------------------------------------
    # Internal: bootstrap loop
    # ------------------------------------------------------------------

    def _bootstrap(self) -> None:
        """Probe buffered, unprobed volumes until we find a usable first volume
        or determine that streaming is not possible.

        A usable first volume satisfies ALL of:
          1. probe.streamable is True
          2. len(probe.files) == 1   (single-inner-file scope)
          3. is_first_rar_volume(full_bytes) is True

        Disqualifying (→ disengaged=True):
          - probe.streamable is False AND reason does NOT contain "no file header"
          - len(probe.files) != 1 (multi-file or encrypted-headers with no files)
            when the volume IS parseable (i.e., has a FILE_HEAD)

        Non-disqualifying (keep waiting):
          - probe.reason contains "no file header found" — this volume carries
            no FILE_HEAD; the real first volume has not arrived yet.
        """
        # Pre-scan: classify every new buffered index as RAR or non-RAR before
        # the main probe loop.  This ensures that when _engage() is called and
        # replays the buffer, ALL non-RAR files are already in self._ignored —
        # even those whose sorted position comes AFTER the first good RAR volume.
        for idx in sorted(self._unprobed):
            path = self._buffer[idx]
            try:
                head = _read_head(path, 6)
            except OSError:
                continue
            if not _is_rar_volume(head):
                self._ignored.add(idx)
                self._unprobed.discard(idx)

        for idx in sorted(self._unprobed):
            if self.engaged or self.disengaged:
                break

            path = self._buffer[idx]

            try:
                head = _read_head(path, _HEAD_SIZE)
            except OSError:
                # Unreadable volume — skip silently; will be retried if re-polled
                continue

            self._unprobed.discard(idx)
            probe = ArchiveProbe.probe(head, self.password)

            # Usable first volume: streamable, single inner file, AND vol 0.
            # is_first_rar_volume only needs the header area, which sits inside
            # the same 64 KB head the probe already parsed.
            if (
                probe.streamable
                and len(probe.files) == 1
                and is_first_rar_volume(head)
            ):
                inner = probe.files[0].name if probe.files else "?"
                logger.info("[DRAIN] engaging: idx=%d inner=%r (stored single-file %s)",
                            idx, inner, probe.fmt)
                self._engage(probe, idx)
                return

            # Streamable but NOT single-file → multi-inner-file first volume.
            # Explicit disqualifier (out of scope): always fall back.
            if probe.streamable and len(probe.files) != 1:
                self._disengage_reason = (
                    "multi-file RAR (%d inner files) — out of flux-tendu scope; "
                    "using normal extraction" % len(probe.files))
                logger.info("[DRAIN] disengage idx=%d: %s", idx, self._disengage_reason)
                self.disengaged = True
                return

            # A streamable single-file volume that is NOT the first volume
            # (no usable FILE_HEAD here) — keep waiting for vol 0.
            if "no file header" in probe.reason:
                # Continuation volume: keep waiting for the first volume.
                continue

            # Non-streamable for a structural reason (compressed, encrypted,
            # non-RAR, etc.) → fall back.
            if not probe.streamable:
                self._disengage_reason = "%s — using normal extraction" % probe.reason
                logger.info("[DRAIN] disengage idx=%d: %s", idx, self._disengage_reason)
                self.disengaged = True
                return

        # No usable first volume found yet — still waiting.

    def _engage(self, probe, anchor_idx: int) -> None:
        """Construct the StreamingDemuxer and start the contiguous feed walk.

        The walk begins at ``anchor_idx`` (the first volume); indices below it are
        non-RAR (e.g. a leading .nfo) and irrelevant to the single archive.
        """
        self.extract_dir.mkdir(parents=True, exist_ok=True)
        self._demuxer = StreamingDemuxer(
            self.extract_dir,
            probe,
            on_abort=self._on_abort,
            should_stop=self.should_stop,
        )
        self.engaged = True
        self._frontier = anchor_idx - 1
        self._drain_feed()

    # ------------------------------------------------------------------
    # Internal: contiguous feed walk
    # ------------------------------------------------------------------

    def _drain_feed(self) -> None:
        """Feed RAR volumes to the demuxer in logical order (NZB order for opaque names),
        assigning a DENSE 0-based ordinal and skipping non-RAR files.

        Walks indices upward from the anchor and stops at the first index that
        has not arrived yet, so a lagging middle volume is WAITED for rather than
        jumped (jumping it would make the demuxer drop it and force a needless
        fallback). Non-RAR files (par2/nfo/sfv) are classified and skipped
        without consuming an ordinal.
        """
        if self._demuxer is None or self.aborted:
            return
        while not self.aborted:
            if self.should_stop and self.should_stop():
                self.request_abort("download cancelled or damaged volume")
                return
            nxt = self._frontier + 1
            if nxt not in self._buffer:
                return  # not arrived yet — never jump a gap of unknown content
            if nxt in self._ignored:
                self._frontier = nxt
                continue
            path = self._buffer[nxt]
            try:
                head = _read_head(path, 6)
            except OSError:
                return  # transient read failure — retry on the next poll
            if not _is_rar_volume(head):
                self._ignored.add(nxt)
                self._frontier = nxt
                continue
            if nxt not in self._fed:
                if not self._feed(nxt, path, self._rar_seq):
                    # Transient full-read failure (after the head read succeeded):
                    # do NOT advance — retry this same index on the next poll so
                    # the dense ordinal stays in sync (advancing here would skip
                    # the volume forever and shift every later ordinal by one).
                    return
                if self.aborted:
                    return
                self._rar_seq += 1
            self._frontier = nxt

    def _feed(self, idx: int, path: Path, ordinal: int) -> bool:
        """Hand a volume to the demuxer BY PATH with its dense ordinal
        (idempotent per index). The demuxer streams it from disk straight into
        the destination writer — the volume is never loaded whole into RAM (a
        multi-GB volume used to cost several times its size in transient
        copies). Returns True if the volume was fed (or was already fed), False
        on a transient open failure so the caller can retry without advancing
        the ordinal; a failure once streaming has started aborts the demuxer
        (bytes are already on the destination) and the caller falls back."""
        if idx in self._fed:
            return True
        if self._demuxer is None or self.aborted:
            return False
        try:
            real = os.fspath(path)
            with open(real, "rb") as fh:
                fh.read(1)
        except OSError:
            return False
        self._fed.add(idx)
        self._demuxer.add_volume_path(real, ordinal)
        return True

    # ------------------------------------------------------------------
    # Public API: finalize
    # ------------------------------------------------------------------

    @property
    def bytes_written(self) -> int:
        """Bytes the flux-tendu drain has written to the destination so far
        (0 while it has not engaged)."""
        dx = self._demuxer
        return int(getattr(dx, "bytes_written", 0)) if dx is not None else 0

    def finish(self, download_ok: bool) -> "DrainResult":
        """Finalize the drain and return a DrainResult.

        Retry pending reads only after a successful download.

        Then:
        - if download_ok AND engaged AND NOT aborted → call demuxer.finalize()
          and map its DemuxResult to a DrainResult.
        - else → DrainResult(engaged, ok=False, reason=<why>).

        INVARIANT: this method NEVER deletes (unlinks) any volume path.
        The demuxer may delete its own partial output on abort; that is
        the demuxer's responsibility, not ours.
        """
        # Final pass: advance the contiguous walk over anything buffered but not
        # yet fed (download is complete here, so all gaps are now resolvable).
        if not download_ok:
            self.request_abort("download failed")
        if self.engaged and not self.aborted and self._demuxer is not None:
            self._drain_feed()

        # Guard: must have engaged (found a usable first volume)
        if not self.engaged:
            reason = self._disengage_reason or (
                "no first RAR volume found among %d tagged file(s) "
                "(only continuation volumes / non-RAR seen)" % len(self._buffer)
            )
            return DrainResult(
                engaged=False,
                ok=False,
                reason=reason,
                files_written=[],
            )

        # Guard: download failed
        if not download_ok:
            return DrainResult(
                engaged=True,
                ok=False,
                reason="download failed",
                files_written=[],
            )

        # Guard: controller was aborted (CRC mismatch etc.; Task 3 fills this in)
        if self.aborted:
            return DrainResult(
                engaged=True,
                ok=False,
                reason="aborted",
                files_written=[],
            )

        # Happy path: finalize the demuxer.
        demux_result = self._demuxer.finalize()
        return DrainResult(
            engaged=True,
            ok=demux_result.ok,
            reason=demux_result.reason,
            files_written=list(demux_result.files_written),
        )

    # ------------------------------------------------------------------
    # Public API: abort (Task 3)
    # ------------------------------------------------------------------

    def request_abort(self, reason: str) -> None:
        """Called by the PAR2 path (or any external caller) when a repair event
        occurs mid-stream.

        - Sets aborted=True (idempotent).
        - If the demuxer is active (engaged), aborts it so that it deletes its
          partial output via its own _cleanup().  The demuxer's on_abort
          callback (our _on_abort) will fire, which is a no-op since aborted is
          already True.
        - NEVER unlinks an input volume.
        - After this call, poll/_feed are inert; finish() returns ok=False.
        """
        if self.aborted:
            return
        self.aborted = True
        if self._demuxer is not None:
            # Delegating cleanup to the demuxer's PUBLIC abort seam: it closes
            # writers + deletes partial output, then calls our _on_abort
            # (a no-op since self.aborted is already True). Idempotent.
            self._demuxer.abort(reason)

    # ------------------------------------------------------------------
    # Internal: abort callback (fired by demuxer on CRC mismatch / parse error)
    # ------------------------------------------------------------------

    def _on_abort(self, reason: str) -> None:
        """Called by the demuxer on CRC mismatch or other structural failure.

        The demuxer already deleted its partial output before calling this.
        All we do here is record the aborted state.  Idempotent.
        """
        self.aborted = True
