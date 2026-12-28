"""
Multiprocess download engine
============================

Escapes the CPython GIL by sharding an NZB's *files* across worker processes.
Files in an NZB are independent, so each process downloads a disjoint subset and
writes its own complete output files to the shared output directory -- there is
NO cross-process transfer of segment bytes and NO shared mmap/RAM buffer, which
is what makes this both correct and actually faster (pickling 1.25 GB/s of
segment data across processes would defeat the purpose).

Constraints:
- Disk mode only. RAM mode keeps everything in one process's memory, so it is
  not shareable across processes; callers should fall back to the single-process
  engine for RAM mode.
- PAR2 verification / post-processing runs in the MAIN process after all shards
  finish (workers run with incremental_verify=False).
- The provider connection cap is split across processes (sum stays <= cap).

This module is self-contained and importable; throughput must be validated on a
live connection.
"""

from __future__ import annotations

import os
import json
import logging
import sys
import time
import multiprocessing as mp
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


def partition_files(items: List[Tuple[int, int]], n: int) -> List[List[int]]:
    """Greedy longest-processing-time bin-packing of files into ``n`` shards,
    balanced by byte size.

    Args:
        items: list of (file_index, size_bytes).
        n: number of shards.

    Returns:
        A list of ``n`` lists of file indices (some may be empty). Largest files
        are placed first onto the currently-least-loaded shard.
    """
    n = max(1, n)
    shards: List[List[int]] = [[] for _ in range(n)]
    loads = [0] * n
    for idx, size in sorted(items, key=lambda t: t[1], reverse=True):
        k = min(range(n), key=lambda j: loads[j])
        shards[k].append(idx)
        loads[k] += max(0, size)
    return shards


def share_ram_budget(turbo_kwargs: Optional[dict], n: int) -> dict:
    """Engine kwargs for ONE of ``n`` worker processes.

    Every worker owns a RAM spool. With several workers each gets 1/n of the
    budget (the configured one, or the automatic one) — otherwise each would
    size itself on the same free RAM. Returns a new dict."""
    kw = dict(turbo_kwargs or {})
    if n <= 1 or kw.get("ram_spool") is False:
        return kw
    total_mb = int(kw.get("ram_buffer_mb") or 0)
    if total_mb <= 0:
        from .ram_spool import default_budget
        total_mb = default_budget() // (1024 * 1024)
    kw["ram_buffer_mb"] = max(64, total_mb // n)
    return kw


def split_connections(total: int, n: int) -> List[int]:
    """Split the provider connection cap across ``n`` shards using the FULL
    budget: the remainder goes one-each to the first shards (50/3 → 17+17+16,
    not 16×3 = 48 with 2 connections wasted). Every shard gets at least 1
    (the coordinator caps shard count before splitting)."""
    total = max(1, int(total))
    n = max(1, int(n))
    base, rem = divmod(total, n)
    return [max(1, base + (1 if i < rem else 0)) for i in range(n)]


def _ram_budget_mb(options):
    configured = int(options.get("ram_buffer_mb") or 0)
    if configured > 0:
        return configured
    from .ram_spool import default_budget
    return default_budget() // 1048576


def cap_queues(options: Optional[dict]) -> dict:
    """``options`` with the machine-wide queue bounds limited by free RAM (see
    ram_spool.queue_caps), before they are shared between the workers."""
    from .ram_spool import queue_caps
    kw = dict(options or {})
    sizes = [default if kw.get(key) is None else kw[key]
             for key, default in (("raw_queue_size", 16000), ("write_queue_size", 8000))]
    kw["raw_queue_size"], kw["write_queue_size"] = queue_caps(*sizes)
    return kw


def _worker_count(requested: int, total: int, options: dict) -> int:
    """Never start an empty process or multiply a small global budget."""
    caps = [requested if requested > 0 else _auto_process_count(), total]
    caps.append(int(options.get("writer_threads") or 12))
    for key in ("decoder_threads", "raw_queue_size", "write_queue_size"):
        limit = int(options.get(key) or 0)
        if limit > 0:
            caps.append(limit)
    if not options.get("decoder_threads"):
        caps.append(min(24, os.cpu_count() or 8))
    if options.get("ram_spool", True):
        caps.append(max(1, _ram_budget_mb(options) // 64))
    return max(1, min(caps))


def worker_budgets(options, connections, n):
    """Machine-wide counts, versus per-connection depths and per-file policy."""
    opts = dict(options or {})
    budgets = [dict(opts) for _ in range(n)]
    defaults = {"decoder_threads": min(24, os.cpu_count() or 8), "writer_threads": 12,
                "raw_queue_size": 16000, "write_queue_size": 8000, "min_connections": 4}
    if opts.get("ram_spool", True):
        defaults["ram_buffer_mb"] = _ram_budget_mb(opts)
    for key, default in defaults.items():
        total = int(opts.get(key) or default)
        if key == "min_connections":
            total = min(total, connections)
        if key.endswith("_queue_size") and key in opts and opts[key] == 0:
            continue  # explicit unbounded queue
        for row, value in zip(budgets, split_connections(total, n)):
            row[key] = value
    return budgets


def _src_dir() -> str:
    """Absolute path of the project's ``src`` dir (parent of ``core``)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_engine_classes():
    """Import the engine classes in a way that works BOTH from source
    (``core.*`` with ``src/`` on sys.path) AND from a frozen PyInstaller bundle
    (where the modules are packaged under ``src.core.*``). Without this, MP child
    processes in the exe crash with ``ModuleNotFoundError: No module named 'core'``.
    """
    try:
        from src.core.fast_nntp import ServerConfig
        from src.core.turbo_engine_v2 import TurboEngineV2
    except ImportError:
        from core.fast_nntp import ServerConfig
        from core.turbo_engine_v2 import TurboEngineV2
    return ServerConfig, TurboEngineV2


def _parse_files_meta(nzb_path: str, src_dir: str) -> List[Tuple[int, int]]:
    """Parse the NZB once (in the main process) to get (index, size) per file."""
    from .nzb_parser import scan_nzb
    try:
        return [(f.index, f.total_bytes) for f in scan_nzb(nzb_path).files if f.segment_count]
    except Exception:
        return []


def _auto_process_count() -> int:
    """Worker-process count for ``num_processes=0`` (auto).

    One free-threaded worker can share the entire connection budget.
    If an extension has enabled the GIL at runtime, bound the number
    of workers so they do not dilute the connection pool."""
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    if not gil_enabled:
        return 1
    return max(1, min(3, os.cpu_count() or 2))


def _plan_shards(nzb_path: str, src_dir: str, num_processes: int, files_meta=None) -> List[Optional[List[int]]]:
    """File indices for each worker process. ``[None]`` means a single worker
    takes the whole NZB — in that (default, free-threaded) case the parent does
    not parse the NZB at all: the worker parses it anyway. An empty list means
    the NZB could not be parsed."""
    wanted = num_processes if num_processes and num_processes > 0 else _auto_process_count()
    if wanted == 1:
        return [None]
    if files_meta is None:
        files_meta = _parse_files_meta(nzb_path, src_dir)
    if not files_meta:
        return []
    n = max(1, min(wanted, len(files_meta)))
    return [s for s in partition_files(files_meta, n) if s]


# Per-shard row layout in the shared stats array:
#   0 bytes_downloaded  1 segments_downloaded  2 segments_total  3 errors
#   4 connections(active)  5 raw_queue depth  6 write_queue depth
#   7 clean (1 once the shard finished with TurboEngineV2.download_clean True)
# 0 bytes, 1 segments done, 2 segments total, 3 errors, 4 connections, 5 raw queue,
# 6 write queue, 7 clean, 8 spool RAM peak (MB, 0 = spool not used), 9 forced flushes,
# 10 missing articles, 11 spool RAM in use now (MB), 12 spool RAM budget (MB),
# 13 payload clean (TurboEngineV2.payload_clean), 14 missing articles that
# belong to PAR2 recovery volumes, 15 the shard could not open any connection,
# 16 articles decoded, 17 articles written, 18 pipeline depth, 19 back-pressure
# (ms the connections waited on the decoders, TurboEngineV2.backpressure_seconds),
# 20 CPU time of the worker process (ms), 21 files completed, 22 epoch (ms) at
# which the worker process entered its code, 23 epoch (ms) at which its
# connections were ready (0 = not yet), 24 articles answered 430 then delivered
# on a second request, 25-28 the first articles that stayed missing, each as
# (file index + 1) << 32 | article number (0 = none), 29-31 spare
_STATS_SLOTS = 32
_MISSING_SLOTS = (25, 26, 27, 28)


def _publish_stats(stats_array, base: int, stats, eng) -> None:
    """Write one worker's live figures into its row of the shared array.
    Never raises: a half-built engine or a missing attribute leaves the slot."""
    def put(slot, value):
        try:
            stats_array[base + slot] = int(value())
        except Exception:
            pass

    put(0, lambda: stats.bytes_downloaded)
    put(1, lambda: stats.segments_downloaded)
    put(2, lambda: stats.segments_total)
    put(3, lambda: stats.errors)
    # Live connection + queue depth: the main process cannot see these.
    put(4, lambda: sum(1 for c in eng._connections if c and c.socket))
    put(5, lambda: eng._raw_queue.qsize())
    put(6, lambda: eng._write_queue.qsize())
    put(10, lambda: stats.missing)
    put(16, lambda: stats.segments_decoded)
    put(17, lambda: stats.segments_written)
    put(18, lambda: (eng._adaptive_pipeline.depth if eng._adaptive_pipeline is not None
                     else eng.pipeline_depth))
    put(19, lambda: eng.backpressure_seconds() * 1000)
    put(20, lambda: time.process_time() * 1000)
    put(21, lambda: stats.files_completed)
    put(23, lambda: getattr(eng, "t_connected", 0.0) * 1000)
    put(24, lambda: stats.missing_recovered)
    gone = list(getattr(eng, "missing_articles", ()) or ())[:len(_MISSING_SLOTS)]
    for slot, (file_index, number, _mid) in zip(_MISSING_SLOTS, gone):
        put(slot, lambda f=file_index, n=number: ((int(f) + 1) << 32) | (int(n) & 0xFFFFFFFF))
    spool = getattr(eng, "_spool", None)
    put(11, lambda: spool.ram_in_use // (1024 * 1024) if spool is not None else 0)
    put(12, lambda: spool.budget // (1024 * 1024) if spool is not None else 0)


# Separate from the stable public stats row. One writer per process.
_METRICS = ("parse_start_ms", "parse_end_ms", "first_connected_ms", "first_body_ms",
            "first_article_ms", "last_article_ms", "files_closed_ms", "disk_bytes",
            "disk_write_us", "disk_write_max_us", "disk_calls", "disk_closes",
            "disk_close_us", "disk_close_max_us", "spool_pressure_pct")


def _publish_metrics(metrics, eng):
    if metrics is None:
        return
    row, _ = metrics
    for i, name in enumerate(_METRICS[:7]):
        row[i] = int(getattr(eng, "t_" + name[:-3], 0) * 1000)
    spool = eng._spool
    for i, name in enumerate(_METRICS[7:-1], 7):
        row[i] = int(getattr(spool, name, 0) if spool is not None else eng.spool_stats.get(name, 0))
    row[-1] = (100 * spool.ram_in_use // max(1, spool.budget)) if spool else 0


def _merge_metrics(metrics):
    out = {}
    for i, name in enumerate(_METRICS):
        values = [row[i] for row, _ in metrics]
        if name in ("parse_start_ms", "first_connected_ms", "first_body_ms", "first_article_ms"):
            out[name] = min((v for v in values if v), default=0)
        elif name in ("disk_bytes", "disk_write_us", "disk_calls", "disk_closes", "disk_close_us"):
            out[name] = sum(values)
        else:
            out[name] = max(values, default=0)
    return out


def _watch_stop(stop_event, on_stop, done, poll: float = 0.05):
    """Call ``on_stop()`` when the parent sets ``stop_event``; give up when
    ``done`` (a plain threading.Event of THIS process) is set.

    The shared event is only ever POLLED (``is_set``), never waited on. A
    process that ends while one of its threads sleeps in
    ``multiprocessing.Event.wait`` stays registered as a sleeper for ever, and
    the next ``set()`` in the parent then waits for it to wake up — for ever
    (the Stop button froze the whole application once the download worker
    had exited). Returns the watcher thread."""
    import threading

    def run():
        while not done.is_set():
            try:
                if stop_event.is_set():
                    on_stop()
                    return
            except Exception:
                return
            done.wait(poll)

    t = threading.Thread(target=run, name="DLER-StopWatch", daemon=True)
    t.start()
    return t


def _bridge_pause(pause_event, stop_event, eng, poll: float = 0.05, done=None):
    """Mirror the parent's pause flag onto this process's engine.

    The parent cannot call ``eng.pause()`` across the process boundary; it
    sets a shared event instead. Returns the watcher thread (None without a
    flag). On stop the engine is always left resumed. ``done`` (a
    threading.Event of this process) ends the watcher; the shared events are
    only polled, see ``_watch_stop``."""
    if pause_event is None:
        return None
    import threading
    if done is None:
        done = threading.Event()

    def run():
        paused = False
        while not done.is_set() and not stop_event.is_set():
            want = pause_event.is_set()
            if want != paused:
                paused = want
                try:
                    (eng.pause if want else eng.resume)()
                except Exception:
                    pass
            done.wait(poll)
        if paused:
            try:
                eng.resume()
            except Exception:
                pass

    t = threading.Thread(target=run, name="DLER-PauseBridge", daemon=True)
    t.start()
    return t


def spool_report(agg: Dict[str, int]) -> str:
    """One log line about the RAM spool of the download that just ended."""
    peak = int(agg.get("spool_peak_mb", 0) or 0)
    forced = int(agg.get("spool_forced", 0) or 0)
    if peak <= 0:
        return "[SPOOL] inactive (legacy scratch write path)"
    line = f"[SPOOL] RAM spool active: peak {peak} MB, {forced} forced flush(es)"
    if forced:
        line += " - RAM budget too small for this download, raise turbo.ram_buffer_gb"
    return line


def _aggregate(stats_array, n: int) -> Dict[str, int]:
    """Sum the per-shard rows into a single aggregate dict. ``clean`` is 1 only
    when EVERY shard reported a clean download (it stays 0 until they finish)."""
    agg = {"bytes_downloaded": 0, "segments_downloaded": 0,
           "segments_total": 0, "errors": 0,
           "connections": 0, "raw_queue": 0, "write_queue": 0, "clean": 1,
           "spool_peak_mb": 0, "spool_forced": 0,
           "missing": 0, "spool_ram_mb": 0, "spool_budget_mb": 0,
           "payload_clean": 1, "missing_recovery": 0, "connect_failed": 0,
           "segments_decoded": 0, "segments_written": 0, "depth": 0,
           "blocked_ms": 0, "cpu_ms": 0, "files_completed": 0,
           "worker_up_ms": 0, "connected_ms": 0,
           "missing_recovered": 0, "missing_where": []}
    for sid in range(n):
        base = sid * _STATS_SLOTS
        agg["bytes_downloaded"] += stats_array[base + 0]
        agg["segments_downloaded"] += stats_array[base + 1]
        agg["segments_total"] += stats_array[base + 2]
        agg["errors"] += stats_array[base + 3]
        agg["connections"] += stats_array[base + 4]
        agg["raw_queue"] += stats_array[base + 5]
        agg["write_queue"] += stats_array[base + 6]
        if not stats_array[base + 7]:
            agg["clean"] = 0
        agg["spool_peak_mb"] += stats_array[base + 8]
        agg["spool_forced"] += stats_array[base + 9]
        agg["missing"] += stats_array[base + 10]
        agg["spool_ram_mb"] += stats_array[base + 11]
        agg["spool_budget_mb"] += stats_array[base + 12]
        if not stats_array[base + 13]:
            agg["payload_clean"] = 0
        agg["missing_recovery"] += stats_array[base + 14]
        agg["connect_failed"] += 1 if stats_array[base + 15] else 0
        agg["segments_decoded"] += stats_array[base + 16]
        agg["segments_written"] += stats_array[base + 17]
        agg["depth"] = max(agg["depth"], stats_array[base + 18])
        agg["blocked_ms"] += stats_array[base + 19]
        agg["cpu_ms"] += stats_array[base + 20]
        agg["files_completed"] += stats_array[base + 21]
        if stats_array[base + 22]:
            agg["worker_up_ms"] = (min(agg["worker_up_ms"], stats_array[base + 22])
                                   if agg["worker_up_ms"] else stats_array[base + 22])
        agg["connected_ms"] = max(agg["connected_ms"], stats_array[base + 23])
        agg["missing_recovered"] += stats_array[base + 24]
        for slot in _MISSING_SLOTS:
            packed = stats_array[base + slot]
            if packed:
                agg["missing_where"].append(((packed >> 32) - 1, packed & 0xFFFFFFFF))
    return agg


class CompletedChannel:
    """One-way "file finished" channel: download worker process(es) -> parent.

    A plain pipe (``SimpleQueue``), used with the same ``channel[idx] = path``
    call the workers already make. It replaces a ``multiprocessing.Manager()``
    dict, which cost a whole extra process per download (185-315 ms to spawn)
    and one IPC round trip per entry on every snapshot.

    Workers send ("bad", index, reason) as soon as damage is confirmed and
    ("done" or "incomplete", index, path, written, expected, issue) on close.
    The archive reader consumes poll_events(), including a final emptying read.
    The legacy mapping interface remains available for other clients.
    Worker side : ``channel[global_file_index] = str(final_path)``
    Parent side : ``channel.poll(timeout)`` waits up to ``timeout`` for news,
                  then returns the cumulative ``{index: path}`` dict (a copy).
                  ``dict(channel)`` works too (non-blocking snapshot).

    The parent must keep polling while workers run: a pipe has a small buffer.
    (Workers send through a background forwarder, so a slow reader can never
    block a download thread — see ``_mp_worker``.)
    """

    def __init__(self, ctx=None, *, progress=True):
        self.progress = progress
        self._q = (ctx or mp.get_context("spawn")).SimpleQueue()
        self._seen: Dict[int, str] = {}

    # -- worker side ---------------------------------------------------
    def __setitem__(self, idx, path) -> None:
        self._q.put(("done", idx, path))

    def send(self, event: tuple) -> None:
        """Send any event tuple, e.g. ``("prep", idx, path, allocated_size)``
        when a file is created or ``("wm", idx, contiguous_bytes)`` as its
        contiguous prefix grows (see TurboEngineV2.on_file_prepared/progress)."""
        self._q.put(tuple(event))

    # -- parent side ---------------------------------------------------
    def poll_events(self, timeout: float = 0.0) -> list:
        """Wait up to ``timeout`` for news, then return every event received
        since the last call, in order. ``("done", idx, path)`` events also feed
        the cumulative finished-file dict returned by :meth:`poll`."""
        events = []
        try:
            if self._q.empty() and timeout and timeout > 0:
                self._q._reader.poll(timeout)          # sleeps until data or timeout
            while not self._q.empty():
                ev = self._q.get()
                events.append(ev)
                if ev and ev[0] == "done" and len(ev) >= 3:
                    self._seen[ev[1]] = ev[2]
        except (EOFError, OSError):
            pass                                       # every writer is gone
        return events

    def poll(self, timeout: float = 0.0) -> Dict[int, str]:
        self.poll_events(timeout)
        return dict(self._seen)

    def keys(self):
        return self.poll(0).keys()

    def __getitem__(self, idx):
        return self._seen[idx]

    def __len__(self) -> int:
        return len(self._seen)

    def close(self) -> None:
        try:
            self._q.close()
        except Exception:
            pass


def _wait_any_exit(procs, timeout: float) -> None:
    """Sleep until one of ``procs`` exits or ``timeout`` elapses — whichever
    comes first (process sentinels, not a fixed sleep)."""
    from multiprocessing.connection import wait
    sentinels = [p.sentinel for p in procs if p.is_alive()]
    if not sentinels:
        return
    try:
        wait(sentinels, timeout=timeout)
    except (OSError, ValueError):
        time.sleep(min(timeout, 0.05))


def make_completed_dict():
    """Return a ``multiprocessing.Manager().dict()`` proxy for use as the
    *completed* channel in :func:`download_multiprocess`.

    **Caller responsibility:** The ``Manager`` instance must be kept alive for
    the duration of the download.  Typical usage::

        mgr = multiprocessing.Manager()
        completed = mgr.dict()          # or make_completed_dict() — same thing
        ok = download_multiprocess(..., completed=completed)
        paths = dict(completed)         # {global_nzb_file_index: str(final_path)}
        mgr.shutdown()

    The dict maps **global NZB file index → final on-disk path (str)**.

    **Index stability guarantee:** The global NZB file index (``f.index``) is
    assigned by :meth:`TurboEngineV2._parse_nzb` based on document order in the
    NZB XML.  Every process parses the same NZB file, so the index values are
    deterministic and identical across all shard processes — a child's
    ``completed[idx]`` is unambiguously the same logical file the parent tracks
    in its own ``index → path`` map.  Only the *set of indices assigned to each
    shard* differs (the ``file_indices`` arg); the indices themselves are global.
    """
    mgr = mp.Manager()
    return mgr.dict()


def _mp_worker(src_dir: str, nzb_path: str, server_dict: dict, output_dir: str,
               file_indices: List[int], connections: int,
               turbo_kwargs: Optional[dict], stats_array, shard_id: int,
               stop_event, completed, pause_event=None, metrics=None) -> None:
    """Child-process entry point: download this shard's files. Exit code 0 on
    success, 1 on failure (read by the dispatcher).

    Only global NZB indices cross the process boundary. A dedicated sender
    forwards file failures and closures without blocking the disk writers.
    """
    import threading
    base = shard_id * _STATS_SLOTS
    try:
        stats_array[base + 22] = int(time.time() * 1000)     # this process is up
    except Exception:
        pass
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    ServerConfig, TurboEngineV2 = _load_engine_classes()

    sc = ServerConfig(**server_dict)
    sc.connections = connections

    def on_progress(stats) -> None:
        _publish_stats(stats_array, base, stats, _eng_box.get("eng"))
        _publish_metrics(metrics, _eng_box["eng"])

    _eng_box: dict = {}
    options = dict(turbo_kwargs or {})
    options.update(download_threads=connections, incremental_verify=False)
    eng = TurboEngineV2(sc, output_dir=Path(output_dir), on_progress=on_progress, **options)
    _eng_box["eng"] = eng

    # Completion channel: when the engine finishes and renames a file (Task 5
    # adds the on_volume_tagged hook to TurboEngineV2._finalize_file), record
    # the global NZB file index → final on-disk path in the shared Manager dict
    # so the parent's DrainController can read it without crossing the boundary
    # via bulk data.  Setting the attribute is harmless if Task 5 hasn't landed
    # yet (the engine won't call it until the hook is wired).
    # The engine fires the hook from its writer threads. Never let them block on
    # IPC (a pipe has a small buffer and the parent polls at its own pace): the
    # hook only appends to a local queue; one forwarder thread does the sending.
    _tag_queue = None
    _tag_forwarder = None
    if completed is not None:
        import queue as _queue
        _tag_queue = _queue.SimpleQueue()

        _send_event = getattr(completed, "send", None)

        def _forward_tags() -> None:
            while True:
                item = _tag_queue.get()
                if item is None:
                    return
                try:
                    if item[0] == "done" and _send_event is None:
                        completed[item[1]] = item[2]
                    elif _send_event is not None:
                        _send_event(item)
                except Exception:
                    pass

        _tag_forwarder = threading.Thread(target=_forward_tags, name="DLER-TagForward",
                                          daemon=True)
        _tag_forwarder.start()
        if _send_event is not None:
            eng.on_file_issue = lambda idx, reason: _tag_queue.put(("bad", idx, reason))
            eng.on_file_closed = lambda idx, path, written, expected, issue: _tag_queue.put(
                ("incomplete" if issue else "done", idx, str(path or ""), written, expected, issue))
        else:
            eng.on_volume_tagged = lambda idx, path: _tag_queue.put(("done", idx, str(path)))
        if _send_event is not None and getattr(completed, "progress", True):
            # Event-capable channel: also announce files and their contiguous
            # progress so the parent can relocate/extract WHILE downloading.
            eng.on_file_prepared = lambda idx, path, size: _tag_queue.put(
                ("prep", idx, str(path), int(size)))
            eng.on_file_progress = lambda idx, n: _tag_queue.put(("wm", idx, int(n)))
    else:
        eng.on_volume_tagged = None

    # Cross-process stop: when the dispatcher sets the event, stop this engine.
    _watch_done = threading.Event()
    _watchers = [_watch_stop(stop_event, eng.stop, _watch_done)]
    # Cross-process pause: the Pause button of the parent really suspends reception.
    _watchers.append(_bridge_pause(pause_event, stop_event, eng, done=_watch_done))

    ok = False
    try:
        ok = eng.download_nzb(
            Path(nzb_path),
            only_file_indices=(set(file_indices) if file_indices is not None else None))
        # Tell the parent whether the transfer itself proved the data intact
        # (lets post-processing skip PAR2). Written before exit; the parent's
        # final _aggregate() reads it.
        try:
            # Final figures: the periodic reporter sleeps between two reports and
            # a short download can end before its first one (missing articles
            # would then read 0 in the parent).
            _publish_stats(stats_array, base, eng._stats, eng)
            stats_array[base + 15] = 1 if getattr(eng, "connect_failed", False) else 0
            stats_array[base + 7] = 1 if (ok and eng.download_clean) else 0
            stats_array[base + 13] = 1 if (ok and eng.payload_clean) else 0
            stats_array[base + 14] = int(getattr(eng._stats, "missing_recovery", 0))
            sp = getattr(eng, "spool_stats", None) or {}
            if sp:
                stats_array[base + 8] = max(1, int(sp.get("ram_peak", 0)) // (1024 * 1024))
                stats_array[base + 9] = int(sp.get("forced_flushes", 0))
            _publish_metrics(metrics, eng)
            if metrics is not None and eng.missing_articles:
                # The worker already has the article IDs. Avoid reparsing the
                # entire NZB in the parent to name four missing articles.
                details = [[i, num, mid[:512], *eng.missing_files.get(i, ("?", 0))]
                           for i, num, mid in eng.missing_articles[:len(_MISSING_SLOTS)]]
                payload = json.dumps(details, ensure_ascii=False).encode("utf-8")
                if len(payload) < len(metrics[1]):
                    metrics[1].value = payload
        except Exception:
            pass
    except Exception:
        # A child exception must NEVER propagate to multiprocessing's stderr
        # printer: in the no-console exe sys.stderr is None, so any child crash
        # becomes a cryptic "'NoneType' object has no attribute 'write'" that
        # takes down the whole app. Log it, fail the shard cleanly (exit 1), and
        # let the parent fall back to the normal post-download extraction.
        ok = False
        try:
            import logging, traceback
            logging.getLogger(__name__).error(
                "[MP] shard %s crashed:\n%s", shard_id, traceback.format_exc())
        except Exception:
            pass
    finally:
        # Flush the completion tags before exiting (the parent keeps polling).
        if _tag_forwarder is not None:
            try:
                _tag_queue.put(None)
                # ArchiveEvents has a dedicated pipe reader even during disk I/O.
                # Deliver every final closure before the parent starts repair.
                _tag_forwarder.join(timeout=5 if getattr(completed, "progress", True) else None)
            except Exception:
                pass
        try:
            eng.disconnect()
        except Exception:
            pass
        # Leave no thread of this process touching the shared events when it
        # ends (see _watch_stop).
        _watch_done.set()
        for _w in _watchers:
            if _w is not None:
                _w.join(timeout=2)
    sys.exit(0 if ok else 1)


def missing_report(agg: Dict, nzb_path: str, src_dir: Optional[str] = None) -> List[str]:
    """Log lines naming the articles the server did not have (the figure alone
    says nothing about WHICH article, and so nothing about why). Empty when
    nothing was missing. The NZB is only parsed again when there is something
    to name."""
    lines: List[str] = []
    try:
        recovered = int(agg.get("missing_recovered", 0) or 0)
        missing = int(agg.get("missing", 0) or 0)
        if recovered:
            lines.append(f"[MISSING] {recovered} article(s) answered 430 at first and arrived "
                         f"on the second request (not counted as missing)")
        if not missing:
            return lines
        where = list(agg.get("missing_where") or [])
        names: Dict[int, tuple] = {}
        if "missing_details" in agg:
            for i, number, mid, name, count in agg["missing_details"]:
                names.setdefault(i, (name, count, {}))[2][number] = mid
        elif where:
            try:
                sd = src_dir or _src_dir()
                if sd not in sys.path:
                    sys.path.insert(0, sd)
                ServerConfig, TurboEngineV2 = _load_engine_classes()
                eng = TurboEngineV2(ServerConfig(host="parse.local"), output_dir=Path(nzb_path).parent)
                for f in eng._parse_nzb(Path(nzb_path)):
                    names[f.index] = (f.filename, len(f.segments),
                                      {s.number: s.message_id for s in f.segments})
            except Exception:
                names = {}
        lines.append(f"[MISSING] {missing} article(s) the server answered 430 for, twice:")
        for file_index, number in where:
            name, count, ids = names.get(file_index, (f"file #{file_index}", 0, {}))
            lines.append(f"[MISSING]   {name} article {number}/{count or '?'} <{ids.get(number, '?')}>")
        if missing > len(where):
            lines.append(f"[MISSING]   ... and {missing - len(where)} more")
    except Exception:
        pass
    return lines


def _flow_trace():
    """(FlowTrace, logger) for one download, or (None, None) if unavailable."""
    try:
        import logging
        try:
            from .flow_trace import FlowTrace
        except ImportError:                      # imported as a top-level module
            from core.flow_trace import FlowTrace
        return FlowTrace(), logging.getLogger(__name__)
    except Exception:
        return None, None


def download_multiprocess(
    nzb_path,
    server_config,
    output_dir,
    num_processes: int = 0,
    turbo_kwargs: Optional[dict] = None,
    progress_cb: Optional[Callable[[Dict[str, int]], None]] = None,
    poll_interval: float = 0.25,
    stop_event=None,
    completed=None,
    pause_event=None,
    files_meta=None,
) -> bool:
    """Run a file-sharded multiprocess download.

    Args:
        nzb_path: path to the .nzb.
        server_config: a fast_nntp.ServerConfig (its .connections is the cap,
            split across processes).
        output_dir: shared output directory (each process writes disjoint files).
        num_processes: 0 = auto. Capped by file, connection and resource counts.
        turbo_kwargs: global thread, queue and RAM budgets. Pipeline depth and
            file policy apply to each connection or file.
        progress_cb: receives aggregate stats and effective limits.
        poll_interval: seconds between progress reports.
        stop_event, pause_event: optional shared events for the UI.
        completed: CompletedChannel, legacy mapping or None.
        files_meta: optional (global NZB index, encoded bytes) pairs.

    Returns:
        True if every shard exited successfully.
    """
    nzb_path = str(nzb_path)
    output_dir = str(output_dir)
    src_dir = _src_dir()

    total_conns = max(1, int(getattr(server_config, "connections", 1)))
    turbo_kwargs = cap_queues(turbo_kwargs)
    if turbo_kwargs.get("ram_spool", True):
        turbo_kwargs["ram_buffer_mb"] = _ram_budget_mb(turbo_kwargs)
    wanted = _worker_count(num_processes or 0, total_conns, turbo_kwargs)
    shards = _plan_shards(nzb_path, src_dir, wanted, files_meta)
    if not shards:
        return False
    n = len(shards)
    conn_budgets = split_connections(total_conns, n)

    server_dict = dict(
        host=server_config.host, port=server_config.port,
        username=server_config.username, password=server_config.password,
        use_ssl=server_config.use_ssl, connections=total_conns,
        timeout=server_config.timeout,
    )  # .connections is overridden per shard in _mp_worker

    ctx = mp.get_context("spawn")
    stats_array = ctx.Array("q", n * _STATS_SLOTS)  # zero-initialised
    own_stop = stop_event is None
    if own_stop:
        stop_event = ctx.Event()

    budgets = worker_budgets(turbo_kwargs, total_conns, n)
    metrics = [(ctx.RawArray("q", len(_METRICS)), ctx.RawArray("c", 16384)) for _ in shards]
    logging.getLogger(__name__).info(
        "[MP] effective budgets: connections=%s %s", conn_budgets,
        {k: [row.get(k) for row in budgets] for k in ("min_connections", "decoder_threads",
         "writer_threads", "raw_queue_size", "write_queue_size", "ram_buffer_mb",
         "pipeline_depth", "max_pipeline_depth")})
    flow, flow_log = _flow_trace()

    procs = []

    # What held the rate where it was, written to the application log (the
    # workers have no log file of their own): see flow_trace.py.
    def poll() -> None:
        agg = _aggregate(stats_array, n)
        agg.update(_merge_metrics(metrics))
        agg["processes"] = n
        for key in ("raw_queue_size", "write_queue_size", "decoder_threads",
                    "writer_threads", "min_connections"):
            agg[key] = sum(row[key] for row in budgets)
        if flow is not None:
            try:
                line = flow.update(agg)
                if line:
                    flow_log.info(line)
            except Exception:
                pass
        if progress_cb:
            progress_cb(agg)

    stopped = False
    try:
        for sid, idxs in enumerate(shards):
            if stop_event.is_set():
                stopped = True
                break
            p = ctx.Process(
                target=_mp_worker,
                args=(src_dir, nzb_path, server_dict, output_dir, idxs,
                      conn_budgets[sid],
                      budgets[sid], stats_array, sid, stop_event, completed, pause_event),
                kwargs={"metrics": metrics[sid]},
                name=f"DLER-MP-{sid}",
                daemon=False,
            )
            p.start()
            procs.append(p)
        while any(p.is_alive() for p in procs):
            if stop_event.is_set():
                stopped = True
                for p in procs:
                    if p.is_alive():
                        p.terminate()      # hard-stop the shard immediately
                break
            # Wake as soon as a worker exits instead of sleeping out the interval.
            _wait_any_exit(procs, poll_interval)
            poll()
        poll()
        if flow is not None:
            try:
                flow_log.info(flow.summary())
                final = _aggregate(stats_array, n)
                final["missing_details"] = [detail for _, buf in metrics if buf.value
                                            for detail in json.loads(buf.value)]
                for line in missing_report(final, nzb_path, src_dir):
                    flow_log.info(line)
            except Exception:
                pass
    except KeyboardInterrupt:
        stopped = True
        stop_event.set()
    finally:
        # A failed spawn or progress callback must not leave a child writing
        # while the parent cleans up or starts the next release.
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join()

    return (not stopped) and all(p.exitcode == 0 for p in procs)
