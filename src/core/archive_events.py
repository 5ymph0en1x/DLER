"""Single consumer of completed archive volumes in local and spawned downloads."""
import logging
from pathlib import Path
import queue
import threading

logger = logging.getLogger(__name__)


class ArchiveEvents:
    """Keep receiving IPC while the demuxer is blocked on the destination disk.

    A producer can invalidate the set immediately. Only the consumer may touch
    the demuxer or join the extractor. finish() is the barrier before PAR2.
    """

    def __init__(self, required, drain=None, overlap=None, *, channel=None,
                 should_stop=None, on_progress=None):
        self.required = frozenset(required)
        self.drain = drain
        self.overlap = overlap
        self.channel = channel
        self.should_stop = should_stop
        self.on_progress = on_progress
        self._events = queue.SimpleQueue()
        self._closed = threading.Event()
        self._cancel = threading.Event()
        self._seen = {}
        self._consumer = threading.Thread(target=self._run, name="DLER-Drain", daemon=True)
        self._reader = None
        if drain is not None:
            drain.should_stop = self.cancelled

    def start(self):
        self._consumer.start()
        if self.channel is not None:
            self._reader = threading.Thread(target=self._receive, name="DLER-Volumes", daemon=True)
            self._reader.start()

    def cancelled(self):
        return self._cancel.is_set() or bool(self.should_stop and self.should_stop())

    def issue(self, index, reason):
        if index in self.required and not self._cancel.is_set():
            self._cancel.set()
            logger.warning("[ARCHIVE] volume #%d unavailable (%s), deferring to PAR2", index, reason)
            self._events.put(())

    def closed(self, index, path, written, expected, issue):
        self.submit([("incomplete" if issue else "done", index, path, written, expected, issue)])

    def submit(self, events):
        ready = {}
        for event in events:
            kind, index, *info = event
            if kind == "bad":
                self.issue(index, info[0])
            elif kind in ("done", "incomplete"):
                reason = info[3] if len(info) > 3 else ""
                if kind == "incomplete" or reason or (len(info) >= 3 and info[1] != info[2]):
                    self.issue(index, reason or "segment count mismatch")
                elif info[0] and not self.cancelled():
                    ready[index] = info[0]
        if ready and not self.cancelled():
            self._events.put(ready)

    def _receive(self):
        try:
            while not self._closed.is_set():
                self.submit(self.channel.poll_events(0.1))
            self.submit(self.channel.poll_events(0))
        except Exception:
            logger.exception("[ARCHIVE] could not read completion channel")
            self._cancel.set()

    def _run(self):
        try:
            while not self.cancelled():
                try:
                    batch = self._events.get(timeout=0.25)
                except queue.Empty:
                    batch = {}
                if self.cancelled():
                    break
                if batch is None:
                    # A lost closure is unsafe, even if the global success
                    # threshold was met. Never wait for an unreported volume.
                    missing = self.required.difference(self._seen)
                    if missing:
                        self.issue(min(missing), "no usable file at end of transfer")
                        break
                self._tick(batch or {})
                if batch is None:  # last retry after the final IPC read
                    return
        except Exception:
            logger.exception("[ARCHIVE] streaming failed")
            self._cancel.set()
        finally:
            if self.cancelled():
                try:
                    if self.drain is not None:
                        self.drain.request_abort("download cancelled or damaged volume")
                finally:
                    if self.overlap is not None:
                        self.overlap.abort()

    def _tick(self, batch):
        new = {}
        for idx, raw in batch.items():
            if self._seen.get(idx) != raw:
                self._seen[idx] = raw
                new[idx] = Path(raw)
        if self.drain is not None:
            self.drain.poll(set(new), new)  # empty ticks retry transient open errors
        if self.overlap is not None and not self.cancelled():
            for idx, path in new.items():
                self.overlap.file_done(idx, path)
            if self.drain is None or self.drain.disengaged:
                self.overlap.start_if_ready()
        if self.on_progress is not None:
            try:
                self.on_progress()
            except Exception:
                logger.debug("[ARCHIVE] progress display unavailable", exc_info=True)

    def finish(self, download_ok):
        if not download_ok:
            self._cancel.set()
        self._closed.set()
        if self._reader is not None:
            self._reader.join()
        self._events.put(None)
        self._consumer.join()
        return download_ok and not self.cancelled()
