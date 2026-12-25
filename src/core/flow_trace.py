"""What held a download at the rate it ran: a few lines for the application log.

The speed graph shows THAT a download slowed down, never WHY. The figures the
worker process already publishes are enough to tell the two possible culprits
apart:

* the connections were waiting on the application (``blocked_ms`` grows: the
  decoders, the RAM buffer or the scratch disk could not take the articles as
  fast as they arrived) -> the limit is the machine or the program;
* the connections were never kept waiting, the queues were empty, the RAM
  buffer nearly unused -> everything received was absorbed at once, so the rate
  was set before the data reached this program: the line, the provider, or the
  number of connections.

``FlowTrace.update`` is fed the aggregate dict of ``mp_engine._aggregate`` at
every poll and returns a line when one is due (every second at first, where a
download ramps up, then every five seconds); ``summary`` returns the verdict.
It keeps no reference to the engine and does no I/O: the caller logs.
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

# Share of the time the connections may wait on the application before the
# application is called the limit. A hand-off costs microseconds; a pipeline
# that keeps up stays far below 1 %.
BLOCKED_LIMIT = 0.05
# Share of the logical processors in use above which the processor is named.
CPU_LIMIT = 0.80


class FlowTrace:
    def __init__(self, clock: Callable[[], float] = time.monotonic, early_step: float = 1.0,
                 early_span: float = 10.0, later_step: float = 5.0, cpus: Optional[int] = None,
                 epoch: Optional[float] = None):
        self._clock = clock
        # Wall-clock time of the start: the workers report their own start-up
        # milestones as epochs (another process cannot share a monotonic clock).
        self._epoch = time.time() if epoch is None else epoch
        self.worker_up: Optional[float] = None       # seconds after start
        self.connected: Optional[float] = None
        self._early_step = early_step
        self._early_span = early_span
        self._later_step = later_step
        self._cpus = max(1, int(cpus or os.cpu_count() or 1))
        self._t0 = clock()
        self._last_t = self._t0
        self._last: Dict[str, int] = {}
        self._next = early_step
        self.first_data: Optional[float] = None      # seconds after start
        self.last_article: Optional[float] = None
        self.peak = 0.0                              # MB/s, over one reporting step
        self._rates: List[float] = []                # one per step while receiving
        self._blocked_s = 0.0
        self._conn_s = 0.0                           # connection-seconds observed
        self._cpu_peak = 0.0
        self._ram_peak = 0
        self._ram_budget = 0
        self._metrics = {}

    # ------------------------------------------------------------------
    def update(self, agg: Dict[str, int]) -> Optional[str]:
        """Feed one poll of the workers' figures. Returns a log line when one
        is due, else None. Never raises on a partial dict."""
        now = self._clock()
        t = now - self._t0
        got = int(agg.get("bytes_downloaded", 0) or 0)
        done = int(agg.get("segments_downloaded", 0) or 0) + int(agg.get("missing", 0) or 0)
        total = int(agg.get("segments_total", 0) or 0)
        if self.first_data is None and got > 0:
            self.first_data = t
        up = int(agg.get("worker_up_ms", 0) or 0)
        if self.worker_up is None and up > 0:
            self.worker_up = max(0.0, up / 1000.0 - self._epoch)
        ready = int(agg.get("connected_ms", 0) or 0)
        if self.connected is None and ready > 0:
            self.connected = max(0.0, ready / 1000.0 - self._epoch)
        if self.last_article is None and total > 0 and done >= total:
            self.last_article = t
        # Exact child timestamps supersede parent polling estimates. Do not
        # freeze the last-article time while a later shard is still active.
        self._metrics = dict(agg)
        if agg.get("first_article_ms"):
            self.first_data = max(0.0, agg["first_article_ms"] / 1000 - self._epoch)
        if ready:
            self.connected = max(0.0, ready / 1000 - self._epoch)
        if agg.get("last_article_ms"):
            self.last_article = (max(0.0, agg["last_article_ms"] / 1000 - self._epoch)
                                 if total and done >= total else None)
        self._ram_peak = max(self._ram_peak, int(agg.get("spool_ram_mb", 0) or 0))
        self._ram_budget = max(self._ram_budget, int(agg.get("spool_budget_mb", 0) or 0))
        if t < self._next:
            return None
        self._next = t + (self._early_step if t < self._early_span else self._later_step)

        dt = max(1e-6, now - self._last_t)
        prev = self._last

        def delta(key: str) -> float:
            return max(0.0, float(int(agg.get(key, 0) or 0) - int(prev.get(key, 0) or 0)))

        rate = delta("bytes_downloaded") / 1e6 / dt
        conns = int(agg.get("connections", 0) or 0)
        blocked_s = delta("blocked_ms") / 1000.0
        blocked = min(1.0, blocked_s / (dt * conns)) if conns > 0 else 0.0
        cores = delta("cpu_ms") / 1000.0 / dt
        receiving = self.first_data is not None and (self.last_article is None
                                                     or self.last_article > t - dt)
        if receiving:
            self.peak = max(self.peak, rate)
            if conns > 0:
                self._rates.append(rate)
                self._blocked_s += blocked_s
                self._conn_s += dt * conns
            self._cpu_peak = max(self._cpu_peak, cores)
        self._last = dict(agg)
        self._last_t = now
        return (f"[FLOW] +{t:.0f}s {rate:.0f} MB/s | {conns} conn, depth {int(agg.get('depth', 0) or 0)} | "
                f"queues {int(agg.get('raw_queue', 0) or 0)}/{int(agg.get('write_queue', 0) or 0)} | "
                f"RAM {int(agg.get('spool_ram_mb', 0) or 0)}/{int(agg.get('spool_budget_mb', 0) or 0)} MB | "
                f"decoded {delta('segments_decoded') / dt:.0f}/s written {delta('segments_written') / dt:.0f}/s | "
                f"waiting on the app {blocked * 100:.0f}% | cpu {cores:.1f} | "
                f"scratch {delta('disk_bytes') / 1e6 / dt:.0f} MB/s, "
                f"pressure {int(agg.get('spool_pressure_pct', 0) or 0)}%")

    # ------------------------------------------------------------------
    @property
    def blocked_share(self) -> float:
        """Share of the connections' time spent waiting on the application."""
        return (self._blocked_s / self._conn_s) if self._conn_s > 0 else 0.0

    def verdict(self) -> str:
        """'app' (decode / RAM buffer / scratch disk held the download back),
        'cpu' (processor saturated), 'upstream' (everything received was
        absorbed at once: line, provider or number of connections), or
        'unknown' (nothing was observed)."""
        if not self._rates:
            return "unknown"
        if self.blocked_share >= BLOCKED_LIMIT:
            return "app"
        if self._cpu_peak >= CPU_LIMIT * self._cpus:
            return "cpu"
        return "upstream"

    def summary(self) -> str:
        """One line once the download phase is over."""
        end = self._clock() - self._t0
        rates = sorted(self._rates)
        median = rates[len(rates) // 2] if rates else 0.0
        words = {
            "app": "the application held the download back (decoding, RAM buffer or scratch disk)",
            "cpu": "the processor was saturated",
            "upstream": "the application absorbed everything it received: the rate was set upstream "
                        "(line, provider, number of connections)",
            "unknown": "nothing observed",
        }[self.verdict()]

        def at(v: Optional[float]) -> str:
            return f"+{v:.1f}s" if v is not None else "never"

        m = self._metrics
        def stamp(key):
            value = m.get(key)
            return f"+{max(0, value / 1000 - self._epoch):.3f}s" if value else "n/a"

        extra = ""
        if m.get("parse_start_ms"):
            extra = (f" | XML {stamp('parse_start_ms')}..{stamp('parse_end_ms')}, "
                     f"first auth {stamp('first_connected_ms')}, last auth {stamp('connected_ms')}, "
                     f"first BODY {stamp('first_body_ms')}, first article {stamp('first_article_ms')}")
        last, closed = m.get("last_article_ms"), m.get("files_closed_ms")
        if last and closed:
            extra += f" | scratch drain {max(0, closed - last) / 1000:.3f}s"
        if m.get("disk_calls"):
            calls = m["disk_calls"]
            extra += (f", {calls} writes mean {m['disk_write_us'] / calls / 1000:.2f}ms "
                      f"max {m['disk_write_max_us'] / 1000:.2f}ms, "
                      f"{m['disk_bytes'] / 1e6:.1f} MB on disk")

        if m.get("disk_closes"):
            extra += (f", {m['disk_closes']} closes mean "
                      f"{m['disk_close_us'] / m['disk_closes'] / 1000:.2f}ms "
                      f"max {m['disk_close_max_us'] / 1000:.2f}ms")

        return (f"[FLOW] summary: worker process up {at(self.worker_up)}, connected {at(self.connected)}, "
                f"first data {at(self.first_data)}, last article {at(self.last_article)}, "
                f"end +{end:.1f}s | peak {self.peak:.0f} MB/s, median {median:.0f} MB/s | "
                f"RAM buffer peak {self._ram_peak}/{self._ram_budget} MB | "
                f"connections waited on the app {self.blocked_share * 100:.1f}% of the time, "
                f"cpu peak {self._cpu_peak:.1f}/{self._cpus} | {words}{extra}")
