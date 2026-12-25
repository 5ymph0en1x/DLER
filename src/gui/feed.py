"""The link between the download orchestration and the window.

Orchestration threads call the methods of ``ReleaseFeed`` as things happen;
the window asks for ``snapshot()`` when it redraws and gets its own copy, so
it never sees a state half-updated by another thread. No Tk here.

Every method is safe to call from any thread and never raises: a mistake in
what is reported must not disturb a download.
"""
from __future__ import annotations

import copy
import datetime as _dt
import threading
import time
from typing import Callable, List, Optional, Tuple

from . import model as m
from .history import HistoryEntry, new_id

CHART_POINTS = 240          # beyond that, the history is compressed by two


def _safe(fn):
    def wrapper(self, *a, **k):
        try:
            with self._lock:
                return fn(self, *a, **k)
        except Exception:
            return None
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class ReleaseFeed:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.RLock()
        self._clock = clock
        self._r: Optional[m.ReleaseState] = None
        self._nzb_path = ""
        self._recv_meter = m.RateMeter()
        self._final_meter = m.RateMeter()
        self._chart_recv: List[float] = []
        self._chart_dest: List[float] = []
        self._chart_step = 0.5          # seconds between two points (doubles when compressed)
        self._chart_last = 0.0
        self._final_hint = 0            # bytes the release should take at its destination (estimate)
        self._pace = m.Steady()

    # ------------------------------------------------------------ orchestration side
    @_safe
    def begin(self, raw_name: str, total_bytes: int = 0, queue_pos: int = 1, queue_len: int = 1,
              final_kind: str = m.EXTRACT, nzb_path: str = "", scratch_disk: str = "", dest_disk: str = "") -> None:
        """A new release starts: everything about the previous one is dropped."""
        r = m.ReleaseState.new(str(raw_name), int(total_bytes or 0), final_kind)
        r.queue_pos, r.queue_len = max(1, int(queue_pos)), max(1, int(queue_len))
        r.health.scratch_disk, r.health.dest_disk = scratch_disk, dest_disk
        r.started_at = self._clock()
        r.receive.status, r.receive.started_at = m.ACTIVE, r.started_at
        self._r, self._nzb_path = r, str(nzb_path or "")
        self._recv_meter, self._final_meter = m.RateMeter(), m.RateMeter()
        self._chart_recv, self._chart_dest, self._chart_step, self._chart_last = [], [], 0.5, 0.0
        self._final_hint = 0
        self._pace = m.Steady()

    @_safe
    def set_total(self, total_bytes: int = 0, articles_total: int = 0, final_estimate: int = 0) -> None:
        """``final_estimate``: bytes the release should take once at its
        destination (payload of the NZB); used until something better is known."""
        r = self._r
        if r is None:
            return
        try:
            if final_estimate and int(final_estimate) > 0:
                self._final_hint = int(final_estimate)
        except (TypeError, ValueError):
            pass
        if total_bytes and total_bytes > 0:
            r.receive.total_bytes = int(total_bytes)
        if articles_total and articles_total > 0:
            r.health.articles_total = int(articles_total)

    @_safe
    def receive(self, done_bytes: Optional[int] = None, articles_done: Optional[int] = None,
                connections: Optional[int] = None, connections_max: Optional[int] = None,
                raw_queue: Optional[int] = None, write_queue: Optional[int] = None,
                missing: Optional[int] = None, ram_used: Optional[int] = None,
                ram_budget: Optional[int] = None) -> None:
        """Latest figures of the reception; anything left to None is unchanged."""
        r = self._r
        if r is None:
            return
        h = r.health
        if done_bytes is not None and r.receive.status == m.ACTIVE:
            r.receive.done_bytes = max(r.receive.done_bytes, int(done_bytes))
            r.receive.rate = self._recv_meter.update(r.receive.done_bytes, self._clock())
        for name, value in (("articles_done", articles_done), ("connections", connections),
                            ("connections_max", connections_max), ("raw_queue", raw_queue),
                            ("write_queue", write_queue), ("missing", missing),
                            ("ram_used", ram_used), ("ram_budget", ram_budget)):
            if value is not None:
                setattr(h, name, max(0, int(value)))

    @_safe
    def queue_caps(self, raw_cap: int = 0, write_cap: int = 0) -> None:
        if self._r is not None:
            self._r.health.raw_queue_cap, self._r.health.write_queue_cap = int(raw_cap or 0), int(write_cap or 0)

    @_safe
    def disks(self, scratch_free: int = -1, dest_free: int = -1) -> None:
        if self._r is not None:
            self._r.health.scratch_free, self._r.health.dest_free = int(scratch_free), int(dest_free)

    @_safe
    def receive_done(self) -> None:
        r = self._r
        if r is None or r.receive.status == m.DONE:
            return
        r.receive.status, r.receive.ended_at, r.receive.rate = m.DONE, self._clock(), 0.0
        r.paused = False

    @_safe
    def final(self, done_bytes: Optional[int] = None, total_bytes: Optional[int] = None,
              kind: Optional[str] = None, percent: Optional[float] = None,
              note_key: Optional[str] = None, note_args: Optional[dict] = None) -> None:
        """Progress of the write to the destination (extraction or copy)."""
        r = self._r
        if r is None or r.final.status in (m.DONE, m.SKIPPED, m.FAILED):
            return
        st = r.final
        now = self._clock()
        if st.status != m.ACTIVE:
            st.status, st.started_at = m.ACTIVE, now
            if r.verify.started_at > 0 and r.verify.ended_at <= 0:
                r.verify.ended_at = now
            # The final write only starts once the check (or the repair) is over.
            if r.par2_state == m.PAR2_VERIFYING:
                r.par2_state, r.verify.percent = m.PAR2_VERIFIED, None
            elif r.par2_state == m.PAR2_REPAIRING:
                r.par2_state, r.verify.percent = m.PAR2_REPAIRED, None
        if kind in (m.EXTRACT, m.MOVE):
            st.kind = kind
        # The total: the largest of what the caller announces, what was already
        # known and the estimate from the NZB (an archive may announce its
        # files one by one: a partial sum must never shrink the total).
        if total_bytes is not None and total_bytes > 0:
            st.total_bytes = max(st.total_bytes, int(total_bytes))
        if self._final_hint > st.total_bytes:
            st.total_bytes = self._final_hint
        if done_bytes is not None:
            st.done_bytes = max(st.done_bytes, int(done_bytes))
            st.percent = None
            st.rate = self._final_meter.update(st.done_bytes, now)
        elif percent is not None:
            st.percent = float(percent)
            if st.total_bytes > 0:                   # a percentage alone (7z): estimate the bytes
                share = min(100.0, max(0.0, st.percent)) / 100.0
                st.done_bytes = max(st.done_bytes, int(st.total_bytes * share))
                st.rate = self._final_meter.update(st.done_bytes, now)
        if note_key is not None:
            st.note_key, st.note_args = note_key, dict(note_args or {})

    @_safe
    def final_reset(self) -> None:
        """The final write that was running is abandoned and will start again
        from nothing (an extraction during the download that failed: the
        regular one takes over after the check). Without this the tile keeps
        the old figures and the window says "extracting" while PAR2 runs."""
        r = self._r
        if r is None or r.final.status != m.ACTIVE:
            return
        kind = r.final.kind
        r.final = m.StageState(kind)
        self._final_meter = m.RateMeter()

    @_safe
    def final_done(self, skipped: bool = False) -> None:
        r = self._r
        if r is None or r.final.status in (m.DONE, m.SKIPPED):
            return
        if r.final.status != m.ACTIVE and skipped:
            r.final.status = m.SKIPPED
            return
        r.final.status, r.final.ended_at, r.final.rate = m.DONE, self._clock(), 0.0
        if r.final.started_at <= 0:
            r.final.started_at = r.final.ended_at

    @_safe
    def par2_state(self, state: str, blocks: Optional[int] = None) -> None:
        r = self._r
        if r is None:
            return
        now = self._clock()
        if state in (m.PAR2_VERIFYING, m.PAR2_REPAIRING) and r.verify.started_at <= 0:
            r.verify.started_at = now
        if state in (m.PAR2_NOT_NEEDED, m.PAR2_VERIFIED, m.PAR2_REPAIRED, m.PAR2_IMPOSSIBLE):
            if r.verify.started_at > 0 and r.verify.ended_at <= 0:
                r.verify.ended_at = now
            r.verify.percent = None
        r.par2_state = state
        if blocks is not None:
            r.par2_blocks = max(0, int(blocks))

    def par2_event(self, kind: str, value) -> None:
        """Callback for ``PostProcessor.par2_event_cb``."""
        if kind == "phase" and value == "verifying":
            self.par2_state(m.PAR2_VERIFYING)
        elif kind == "phase" and value == "repairing":
            self.par2_state(m.PAR2_REPAIRING)
        elif kind in ("blocks", "percent"):
            with self._lock:
                if self._r is not None:
                    try:
                        if kind == "blocks":
                            self._r.par2_blocks = max(0, int(value))
                        else:
                            self._r.verify.percent = min(100.0, max(0.0, float(value)))
                    except (TypeError, ValueError):
                        pass

    @_safe
    def paused(self, flag: bool) -> None:
        if self._r is not None:
            self._r.paused = bool(flag) and self._r.receive.status != m.DONE

    @_safe
    def finish(self, outcome: str, failure: Optional[m.Failure] = None, files_count: int = 0,
               dest_path: str = "", size_bytes: int = 0, message: str = "") -> Optional[HistoryEntry]:
        """The release is over. Returns what the history must remember (None
        when no release was in progress)."""
        r = self._r
        if r is None or r.outcome:
            return None
        now = self._clock()
        if outcome in ("done", "repaired"):
            if r.receive.status != m.DONE:
                r.receive.status, r.receive.ended_at = m.DONE, now
            if r.final.status == m.ACTIVE:
                r.final.status, r.final.ended_at = m.DONE, now
        else:
            for st in (r.receive, r.final):
                if st.status == m.ACTIVE:
                    st.status, st.ended_at = (m.FAILED if outcome == "failed" else m.PENDING), now
        if r.verify.started_at > 0 and r.verify.ended_at <= 0:
            r.verify.ended_at = now
        r.outcome, r.failure, r.ended_at = outcome, failure, now
        r.files_count, r.dest_path, r.paused = int(files_count or 0), str(dest_path or ""), False
        f = failure or m.Failure("")

        def since_start(t):
            return max(0.0, t - r.started_at) if t > 0 else 0.0

        return HistoryEntry(
            id=new_id(), name=r.raw_name,
            size_bytes=int(size_bytes or r.final.total_bytes or r.final.done_bytes or r.receive.done_bytes
                           or r.receive.total_bytes),
            outcome=outcome, reason_code=f.code, message=message or f.raw_message,
            receive_s=r.receive.duration, verify_s=r.verify.duration, final_s=r.final.duration,
            total_s=max(0.0, now - r.started_at), dest_path=r.dest_path, nzb_path=self._nzb_path,
            kept_dir=f.kept_dir, seen=outcome != "failed",
            ended_at=_dt.datetime.now().replace(microsecond=0).isoformat(),
            final_kind=r.final.kind if r.final.duration > 0 else "", files_count=r.files_count,
            verify_offset_s=since_start(r.verify.started_at), final_offset_s=since_start(r.final.started_at),
            articles_done=f.articles_done or r.health.articles_done,
            articles_total=f.articles_total or r.health.articles_total,
            blocks_needed=f.blocks_needed or r.par2_blocks, blocks_available=f.blocks_available,
            disk=f.disk, kept_bytes=f.kept_bytes,
            extra={"dest_touched": True} if f.dest_touched else {})

    @_safe
    def clear(self) -> None:
        self._r = None

    # ------------------------------------------------------------ window side
    @property
    def active(self) -> bool:
        """A release is in progress (not yet finished)."""
        with self._lock:
            return self._r is not None and not self._r.outcome

    def snapshot(self) -> Optional[m.ReleaseState]:
        """A private copy of the current release (None when there is none).
        Also lets the rate meters notice a stall and adds a point to the chart."""
        try:
            with self._lock:
                r = self._r
                if r is None:
                    return None
                now = self._clock()
                if not r.outcome:
                    if r.receive.status == m.ACTIVE:
                        r.receive.rate = self._recv_meter.update(r.receive.done_bytes, now)
                    if r.final.status == m.ACTIVE:
                        r.final.rate = self._final_meter.update(r.final.done_bytes, now)
                    r.pace = self._pace.update(m.limiter(r), now)
                    if now - self._chart_last >= self._chart_step:
                        self._chart_last = now
                        self._chart_recv.append(r.receive.rate if r.receive.status == m.ACTIVE and not r.paused else 0.0)
                        self._chart_dest.append(r.final.rate if r.final.status == m.ACTIVE else 0.0)
                        if len(self._chart_recv) > CHART_POINTS:
                            self._chart_recv = _halve(self._chart_recv)
                            self._chart_dest = _halve(self._chart_dest)
                            self._chart_step *= 2
                return copy.deepcopy(r)
        except Exception:
            return None

    def chart(self) -> Tuple[List[float], List[float]]:
        with self._lock:
            return list(self._chart_recv), list(self._chart_dest)


def _halve(points: List[float]) -> List[float]:
    """Average neighbours two by two: the whole history stays on screen."""
    return [(points[i] + points[i + 1]) / 2 if i + 1 < len(points) else points[i]
            for i in range(0, len(points), 2)]
