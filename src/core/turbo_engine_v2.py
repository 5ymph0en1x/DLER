"""
Turbo Download Engine V2.5 - Maximum Throughput Edition
========================================================

Architecture avec separation complete des threads:

    [Download Threads]     [Decoder Threads]     [Writer Threads]
           |                      |                     |
      Network I/O            CPU (yEnc)            Disk I/O
           |                      |                     |
    +-------------+        +-------------+       +-------------+
    | Raw Queue   |------->| Write Queue |------>| mmap write  |
    | (max: 4000) |        | (max: 2000) |       | lock-free!  |
    +-------------+        +-------------+       +-------------+

Optimisations V2.5:
- LARGE queues (4000+2000) = ~4.8 GB buffer pour 64GB RAM systeme
- Flush reduit (500 segments) pour moins d'I/O
- Finalisation PROGRESSIVE (libere RAM des que fichier complet!)
- del explicite apres write pour forcer liberation memoire
- gc.collect() periodique (toutes les 5s)
- Monitoring RAM en temps reel
- SSL/TLS optimise: TLS 1.3, ciphers AES-GCM

Target: Debit maximal 10 Gbps avec RAM controlee
"""

import os
import sys
import re
import mmap
import time
import logging
import threading
import gc
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Callable, Tuple, Set
from queue import Queue, Empty, Full, SimpleQueue
from collections import defaultdict, deque
if __package__:
    from .nzb_parser import scan_nzb
else:
    from nzb_parser import scan_nzb

# RAM monitoring
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Incremental verification support
try:
    from .par2_database import Par2FileDatabase, FileVerificationStatus
    from .file_verification import FileVerificationQueue, FileVerificationResult
    HAS_VERIFICATION = True
except ImportError:
    HAS_VERIFICATION = False
    Par2FileDatabase = None
    FileVerificationStatus = None
    FileVerificationQueue = None
    FileVerificationResult = None

_PMC_TYPE = None  # ctypes PROCESS_MEMORY_COUNTERS, built once on first use


def get_process_memory_mb() -> float:
    """Get current process memory usage in MB."""
    global _PMC_TYPE
    if HAS_PSUTIL:
        return psutil.Process().memory_info().rss / 1024 / 1024
    else:
        # Fallback for Windows without psutil (the progress reporter calls this
        # 10x/s: the structure type is created once, not on every call).
        try:
            import ctypes
            if _PMC_TYPE is None:
                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]
                _PMC_TYPE = PROCESS_MEMORY_COUNTERS

            # Use GetProcessMemoryInfo from psapi.dll
            psapi = ctypes.windll.psapi
            kernel32 = ctypes.windll.kernel32
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_PMC_TYPE), ctypes.c_ulong]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            pmc = _PMC_TYPE()
            pmc.cb = ctypes.sizeof(_PMC_TYPE)
            handle = kernel32.GetCurrentProcess()

            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / 1024 / 1024
        except Exception:
            pass
        return 0.0

# Robust imports for both development and PyInstaller
def _import_modules():
    import importlib
    import sys

    # Try different import paths
    fast_nntp_paths = [
        'src.core.fast_nntp',
        'core.fast_nntp',
        'fast_nntp',
    ]
    turbo_yenc_paths = [
        'src.core.turbo_yenc',
        'core.turbo_yenc',
        'turbo_yenc',
    ]

    fast_nntp = None
    turbo_yenc = None

    # Try relative import first
    try:
        from . import fast_nntp as fast_nntp
        from . import turbo_yenc as turbo_yenc
    except ImportError:
        pass

    # Try absolute imports
    if fast_nntp is None:
        for path in fast_nntp_paths:
            try:
                fast_nntp = importlib.import_module(path)
                break
            except ImportError:
                continue

    if turbo_yenc is None:
        for path in turbo_yenc_paths:
            try:
                turbo_yenc = importlib.import_module(path)
                break
            except ImportError:
                continue

    if fast_nntp is None or turbo_yenc is None:
        raise ImportError(f"Could not import fast_nntp ({fast_nntp}) or turbo_yenc ({turbo_yenc})")

    return fast_nntp, turbo_yenc

_fast_nntp_mod, _turbo_yenc_mod = _import_modules()
NNTPConnection = _fast_nntp_mod.NNTPConnection
ServerConfig = _fast_nntp_mod.ServerConfig
TurboYEncDecoder = _turbo_yenc_mod.TurboYEncDecoder
NATIVE_AVAILABLE = _turbo_yenc_mod.NATIVE_AVAILABLE

# v1.3.0: Import retry and adaptive pipeline classes
RetryConfig = _fast_nntp_mod.RetryConfig
AdaptivePipeline = _fast_nntp_mod.AdaptivePipeline
DynamicConnectionPool = _fast_nntp_mod.DynamicConnectionPool
PipelineError = _fast_nntp_mod.PipelineError

logger = logging.getLogger(__name__)


class SpeedTracker:
    """
    Calcul de vitesse avec moyenne mobile exponentielle (EMA).
    Evite les fluctuations brutales du débit affiché.
    """

    def __init__(self, window_seconds: float = 3.0, alpha: float = 0.3):
        """
        Args:
            window_seconds: Fenêtre de temps pour la moyenne mobile
            alpha: Facteur de lissage EMA (0.1=lent, 0.5=rapide)
        """
        self._samples: deque = deque()  # (timestamp, bytes)
        self._window = window_seconds
        self._alpha = alpha
        self._ema_speed = 0.0
        self._last_bytes = 0
        self._last_time = time.time()
        self._lock = threading.Lock()

    def update(self, total_bytes: int) -> float:
        """
        Update avec le total de bytes téléchargés.
        Retourne la vitesse lissée en bytes/sec.
        """
        now = time.time()

        with self._lock:
            # Calcul du delta depuis la dernière mise à jour
            delta_bytes = total_bytes - self._last_bytes
            delta_time = now - self._last_time

            if delta_time <= 0:
                return self._ema_speed

            # Vitesse instantanée
            instant_speed = delta_bytes / delta_time

            # Moyenne mobile exponentielle
            if self._ema_speed == 0:
                self._ema_speed = instant_speed
            else:
                self._ema_speed = self._alpha * instant_speed + (1 - self._alpha) * self._ema_speed

            # Ajouter l'échantillon pour la moyenne sur fenêtre
            self._samples.append((now, total_bytes))

            # Nettoyer les vieux échantillons
            cutoff = now - self._window
            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

            self._last_bytes = total_bytes
            self._last_time = now

            return self._ema_speed

    def get_window_speed(self) -> float:
        """Calcul de la vitesse moyenne sur la fenêtre de temps."""
        with self._lock:
            if len(self._samples) < 2:
                return self._ema_speed

            oldest_time, oldest_bytes = self._samples[0]
            newest_time, newest_bytes = self._samples[-1]

            dt = newest_time - oldest_time
            if dt <= 0:
                return self._ema_speed

            return (newest_bytes - oldest_bytes) / dt

    @property
    def speed_mbps(self) -> float:
        """Vitesse en MB/s (moyenne entre EMA et fenêtre pour stabilité)."""
        ema = self._ema_speed
        window = self.get_window_speed()
        # Moyenne des deux méthodes pour meilleure stabilité
        return (ema + window) / 2 / 1024 / 1024


@dataclass
class NZBSegment:
    """Segment info from NZB."""
    message_id: str
    number: int
    bytes: int
    file_index: int


@dataclass
class NZBFile:
    """File info from NZB."""
    index: int
    filename: str
    size: int
    segments: List[NZBSegment] = field(default_factory=list)
    obfuscated: bool = False  # True if filename is from obfuscated subject


@dataclass
class DecodedSegment:
    """Decoded segment ready for writing."""
    file_index: int
    position: int  # Byte offset in file
    data: bytes
    yenc_filename: Optional[str] = None  # Real filename from yEnc header
    # Whole-file size from the yEnc header (=ybegin size=). This is the REAL
    # size; the NZB only lists per-article sizes that are usually the encoded
    # ones (~3% larger), so it cannot be trusted for the file length.
    file_size: int = 0


# Suffix of a file that is still being downloaded when the engine runs with
# hide_incomplete=True.
PART_SUFFIX = ".dlerpart"


class _WorkQueue:
    """FIFO work queue that can also take items back at the FRONT.

    Articles handed back by a failed connection belong to the oldest files in
    flight; re-queued at the back they would only be fetched at the very end of
    the download, holding their file open (and everything that consumes files
    in order) until then.

    A plain deque: every operation is one atomic C call. As a ``queue.Queue``
    its Python-level mutex was taken once per article by every connection."""

    def __init__(self) -> None:
        self._items: deque = deque()

    def put(self, item) -> None:
        self._items.append(item)

    def put_front(self, items) -> None:
        self._items.extendleft(reversed(list(items)))     # keeps their order

    def get_nowait(self):
        try:
            return self._items.popleft()
        except IndexError:
            raise Empty from None

    def qsize(self) -> int:
        return len(self._items)

    def empty(self) -> bool:
        return not self._items


class _Pipe:
    """Bounded hand-off between two stages of the pipeline (network -> decode
    -> write), with the part of ``queue.Queue``'s interface the engine uses.

    ``queue.Queue`` runs Python code under ONE mutex for every put, get and
    task_done. With 100 download threads and 24 decoders on a free-threaded
    interpreter that mutex became a convoy: the threads spent most of their
    time waiting for it, the decoders starved, the queue filled and the
    download was then throttled to their pace. ``SimpleQueue`` holds its lock
    for a few instructions of C; the bound is enforced beside it and is soft
    (N producers may overshoot it by N items), which is all back-pressure
    needs."""

    __slots__ = ("maxsize", "_q")
    _FULL_POLL = 0.005

    def __init__(self, maxsize: int = 0) -> None:
        self.maxsize = int(maxsize or 0)
        self._q: SimpleQueue = SimpleQueue()

    def qsize(self) -> int:
        return self._q.qsize()

    def empty(self) -> bool:
        return self._q.empty()

    def full(self) -> bool:
        return 0 < self.maxsize <= self._q.qsize()

    def put(self, item, block: bool = True, timeout: Optional[float] = None) -> None:
        if 0 < self.maxsize <= self._q.qsize():
            if not block:
                raise Full
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._q.qsize() >= self.maxsize:
                if deadline is not None and time.monotonic() >= deadline:
                    raise Full
                time.sleep(self._FULL_POLL)
        self._q.put(item)

    def put_nowait(self, item) -> None:
        self.put(item, block=False)

    def get(self, block: bool = True, timeout: Optional[float] = None):
        return self._q.get(block, timeout)                # raises queue.Empty

    def get_nowait(self):
        return self._q.get(False)

    def task_done(self) -> None:                          # nobody joins these
        pass


@dataclass
class _Opening:
    """One download generation. Late connects cannot register in the next one."""
    ready: threading.Event = field(default_factory=threading.Event)
    accepting: bool = True
    streaming: bool = False
    successful: int = 0


@dataclass
class _DownloadWorker:
    """A live download worker: its thread, connection, and retire signal."""
    conn: 'NNTPConnection'
    thread: Optional[threading.Thread] = None
    retire: threading.Event = field(default_factory=threading.Event)
    # Articles this worker has taken from the work queue and not resolved yet.
    # Written by its own thread only (see TurboEngineV2._inflight).
    inflight: int = 0
    # Back-pressure: seconds this worker has spent handing articles to the
    # decoders, and when the hand-off in progress started (0.0 = none).
    blocked: float = 0.0
    put_t0: float = 0.0


_RECOVERY_VOLUME = re.compile(r"\.vol\d+[+-]\d+\.par2$", re.IGNORECASE)


def is_recovery_volume(name: str) -> bool:
    """True for a PAR2 recovery volume (``name.vol000+01.par2``). The PAR2
    index (``name.par2``) is NOT one: the quick check reads it."""
    return bool(name) and _RECOVERY_VOLUME.search(str(name)) is not None


@dataclass
class TurboStatsV2:
    """Real-time statistics."""
    segments_total: int = 0
    bytes_downloaded: int = 0
    segments_downloaded: int = 0
    bytes_decoded: int = 0
    segments_decoded: int = 0
    bytes_written: int = 0
    segments_written: int = 0
    files_total: int = 0
    files_completed: int = 0
    errors: int = 0
    # 430 "no such article" — a normal, PAR2-repairable gap. Tracked separately
    # from errors so it never feeds the AIMD error rate (throttling depth).
    missing: int = 0
    # Among ``missing``: the articles that belong to a PAR2 recovery volume
    # (``*.volNNN+NN.par2``). A hole there leaves the payload proven intact.
    missing_recovery: int = 0
    # Articles the server first answered 430 for, and delivered when asked a
    # second time (not counted in ``missing``).
    missing_recovered: int = 0
    # Articles decoded fine but whose trailer carried no CRC to check. They are
    # not errors, but they stop the download from being declared "clean".
    crc_unverified: int = 0
    start_time: float = field(default_factory=time.time)

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def download_speed_mbps(self) -> float:
        if self.elapsed > 0:
            return self.bytes_downloaded / self.elapsed / 1024 / 1024
        return 0.0


_SPOOLED = "spool"      # handle[0] of a file written through the RAM spool
# RAM spool: an article may end past the NZB's (approximate) file size; accept
# it up to twice that size plus this slack, whatever the yEnc header claims.
_SPOOL_SLACK = 64 * 1024 * 1024


class TurboEngineV2:
    """
    High-performance NZB downloader with separated pipeline.

    Three distinct thread pools:
    1. Download threads - Network I/O only
    2. Decoder threads - CPU-bound yEnc decoding
    3. Writer threads - Disk I/O only
    """

    def __init__(
        self,
        server_config: ServerConfig,
        output_dir: Path = Path("downloads"),
        download_threads: int = 60,  # Increased for 10 Gbps
        decoder_threads: int = 0,    # 0 = auto
        writer_threads: int = 12,    # Increased for throughput
        pipeline_depth: int = 30,    # Initial pipeline depth (adaptive if enabled)
        write_through: bool = False, # Bypass OS cache
        on_progress: Optional[Callable] = None,
        on_file_complete: Optional[Callable[[Path, str], None]] = None,  # Streaming PAR2 callback
        on_first_bytes: Optional[Callable[[str, bytes], None]] = None,  # flux-tendu: first >=64KB of a file
        on_volume_tagged: Optional[Callable[[int, Path], None]] = None,  # MP demux: fired after rename
        raw_queue_size: int = 16000,   # ~12 GB buffer for raw data
        write_queue_size: int = 8000,  # ~6 GB buffer for decoded data
        incremental_verify: bool = True,  # Enable incremental PAR2 verification
        retry_config: Optional[RetryConfig] = None,  # v1.3.0
        use_adaptive_pipeline: bool = True,          # v1.3.0
        min_connections: Optional[int] = None,       # v1.3.0 dynamic pool floor
        max_pipeline_depth: int = 100,               # v1.3.0 AIMD ceiling
        telemetry: bool = False,                     # diagnostic CSV (or DLER_TELEMETRY=1)
        benchmark: bool = False,                     # discard decoded data (no disk/RAM) — perf tuning
        hide_incomplete: bool = False,               # download under "<name>.dlerpart" until complete
        ram_spool: bool = True,                      # assemble in RAM, write the scratch disk once, in order
        ram_buffer_mb: int = 0,                      # RAM budget of the spool (0 = auto)
        first_files: Optional[List[str]] = None,     # file names to download before the rest
    ):
        self.server_config = server_config
        # Files to fetch first, in this order; the others follow in NZB order.
        # Used to extract a 7z set while it downloads: its file table is in the
        # LAST volume (see overlapped_7z).
        self.first_files = [str(n) for n in (first_files or [])]
        # RAM spool (see ram_spool.py): the scratch files are assembled in RAM
        # chunks and written once, sequentially, in large unbuffered requests.
        # ram_spool=False falls back to the legacy write_through / mmap paths.
        self.ram_spool = bool(ram_spool)
        self.ram_buffer_mb = max(0, int(ram_buffer_mb or 0))
        self.spool_budget_bytes = 0      # exact budget override (tests); 0 = ram_buffer_mb / auto
        self.spool_chunk = 0             # chunk size override; 0 = auto
        self._spool = None
        self.spool_stats: Dict[str, int] = {}
        # hide_incomplete: a file only appears under its real name once it is
        # complete. Needed to extract WHILE downloading: UnRAR opens a
        # half-written volume it finds under its real name and reads the zeros.
        self.hide_incomplete = bool(hide_incomplete)
        self.output_dir = Path(output_dir)
        self.download_threads = download_threads
        # Keep CPU capacity for network and writer threads.
        self.decoder_threads = decoder_threads or min(os.cpu_count() or 8, 24)
        self.writer_threads = writer_threads
        self.pipeline_depth = pipeline_depth
        self.write_through = write_through
        self.on_progress = on_progress
        self.on_file_complete = on_file_complete  # Called when individual file finishes
        # flux-tendu streaming extraction (Plan 1, Task 6): fired once per file
        # when the contiguous first >=64 KB from offset 0 have been written, so a
        # StreamingRouter can probe the archive header early. Best-effort: if the
        # 64 KB prefix never becomes contiguous before the file completes, it is
        # fired at finalization instead. The Router degrades gracefully either way.
        self.on_first_bytes = on_first_bytes
        # MP-overlapped demux (Plan 2, Task 5): fired once per file, after close+rename,
        # with (global_file_index, final_path_after_rename). Default None = no-op.
        self.on_volume_tagged = on_volume_tagged
        # A closed scratch file may still need PAR2. The early notification is
        # emitted only on a definitive fault, never on a first 430 or absent CRC.
        self.on_file_issue = None
        self.on_file_closed = None
        self._file_issues = {}
        self.missing_files = {}
        # Overlapped consumers (relocate / extract WHILE downloading). Both
        # default to None (no-op, zero cost):
        #   on_file_prepared(file_index, path, allocated_size)
        #       once per file, in NZB order, before any data flows;
        #   on_file_progress(file_index, n)
        #       the first n bytes of that file are on disk, final and correct
        #       (contiguous from offset 0). Reported every `progress_granularity`
        #       bytes of advance; completion is signalled by on_volume_tagged.
        self.on_file_prepared: Optional[Callable[[int, Path, int], None]] = None
        self.on_file_progress: Optional[Callable[[int, int], None]] = None
        self.progress_granularity = 64 * 1024 * 1024
        # Per-file contiguous-prefix tracking for on_first_bytes (only used when
        # on_first_bytes is set). Keyed by file_index.
        self._first_bytes_fired: Set[int] = set()
        self._first_bytes_prefix: Dict[int, int] = {}   # file_idx -> contiguous bytes from 0
        self._first_bytes_pending: Dict[int, Dict[int, int]] = {}  # file_idx -> {pos: end}
        self._first_bytes_lock = threading.Lock()
        # As configured; the sizes in effect follow free RAM (see _size_queues).
        self._queue_config = (raw_queue_size, write_queue_size)
        self.raw_queue_size = raw_queue_size
        self.write_queue_size = write_queue_size
        self.incremental_verify = incremental_verify

        # v1.3.0: Retry, adaptive pipeline (throughput-AIMD), dynamic pool
        self.retry_config = retry_config or RetryConfig()
        self.use_adaptive_pipeline = use_adaptive_pipeline

        cap = max(1, server_config.connections)            # provider hard cap
        self._max_conns = cap
        floor = 4 if min_connections is None else min_connections
        self._effective_min_conns = max(1, min(floor, cap))

        self._adaptive_pipeline: Optional[AdaptivePipeline] = None
        if use_adaptive_pipeline:
            self._adaptive_pipeline = AdaptivePipeline(
                initial_depth=pipeline_depth,
                max_depth=max(pipeline_depth, max_pipeline_depth),
            )

        self._dynamic_pool = DynamicConnectionPool(
            min_connections=self._effective_min_conns,
            max_connections=cap,
            target_connections=cap,
        )

        # Connections + dynamic worker registry + in-flight accounting
        self._connections: List[NNTPConnection] = []
        self._needs_reconnect = False
        self._workers: List["_DownloadWorker"] = []
        self._workers_lock = threading.Lock()
        # In-flight articles = _inflight_base (the _inflight_inc/_dec counter)
        # + every worker's own count; see the _inflight property.
        self._inflight_base = 0
        self._inflight_lock = threading.Lock()
        # Diagnostic telemetry (opt-in via DLER_TELEMETRY=1 or telemetry=True):
        # 1 CSV row/sec to dler_telemetry_<pid>.csv. Back-pressure (time the
        # download workers wait on _raw_queue.put) is always measured: see
        # backpressure_seconds.
        self._telemetry = bool(telemetry) or os.environ.get("DLER_TELEMETRY") == "1"
        self._blocked_retired = 0.0      # back-pressure seconds of workers that have exited
        self._asked_twice: Set[str] = set()                     # see _ask_again
        self.missing_articles: List[Tuple[int, int, str]] = []  # (file index, number, id)
        self.t_connected = 0.0           # epoch: connections of the current download ready
        # Files whose last article has been written are closed, renamed and
        # announced by these threads, never by a writer (see _advance_file_progress).
        self.finalizer_threads = 2
        self._finalize_q: SimpleQueue = SimpleQueue()
        self._finalizers: List[threading.Thread] = []
        self._benchmark = bool(benchmark)
        self._work_queue: Optional[Queue] = None
        self._segment_map: Dict[str, NZBSegment] = {}
        self._parse_indices = None
        self._next_conn_id = 0
        self._opening = _Opening()
        self._pending_connections = {}
        self.t_parse_start = self.t_parse_end = 0.0
        self.t_first_connected = self.t_first_body = self.t_first_article = 0.0
        self.t_last_article = self.t_files_closed = 0.0
        self._scale_up_thread: Optional[threading.Thread] = None

        # Incremental verification state
        self._par2_db: Optional['Par2FileDatabase'] = None
        self._verify_queue: Optional['FileVerificationQueue'] = None
        self._verification_enabled = False

        # Decoder
        self._decoder = TurboYEncDecoder()

        # State
        self._running_event = threading.Event()  # set=running, cleared=stopped
        # Set when the download phase of the current NZB is over (wakes the
        # controller immediately instead of waiting out its tick).
        self._shutdown_evt = threading.Event()
        # Give up only after this many seconds WITHOUT a single article
        # resolving (there is no cap on total download time).
        self.stall_timeout = 1800.0
        self._paused = False
        self._stop_event = threading.Event()  # set=stop requested, cleared=normal
        self._pause_event = threading.Event()
        self._pause_event.set()  # Not paused initially
        self._stats = TurboStatsV2()

        # Thread-safe counters
        self._lock = threading.Lock()

        # Speed tracker with smoothing
        self._speed_tracker = SpeedTracker(window_seconds=3.0, alpha=0.25)

        # === LARGE QUEUES FOR MAXIMUM THROUGHPUT ===
        # Buffer size determines how much data can be downloaded before backpressure kicks in
        # Each segment ~750KB, so 16000 segments = ~12GB buffer
        # This allows full-speed download even if disk is slower than network
        self._raw_queue = _Pipe()       # (NZBSegment, raw article)
        self._write_queue = _Pipe()     # DecodedSegment
        self._size_queues()

        # File handles with mmap for fast writes
        # Dict[file_index] -> [fd, mmap, size, write_count]
        self._file_handles: Dict[int, List] = {}
        self._file_handles_lock = threading.Lock()
        self._file_locks: Dict[int, threading.Lock] = {}
        self._file_paths_lock = threading.Lock()

        # === PROGRESSIVE FILE FINALIZATION ===
        # Track progress per file to auto-finalize when complete
        # Dict[file_index] -> [segments_written, total_segments]
        self._file_progress: Dict[int, List[int]] = {}
        self._file_info: Dict[int, 'NZBFile'] = {}
        self._progress_lock = threading.Lock()

        # === OBFUSCATED FILE RENAMING ===
        # Track files already renamed: Dict[file_index] -> real_filename
        self._renamed_files: Dict[int, str] = {}
        self._rename_lock = threading.Lock()
        # Idempotent finalization guard: _finalize_file can be reached by BOTH the
        # progressive writer path and the shutdown cleanup loop (a writer still
        # alive at the join timeout races the cleanup → KeyError on the handle del).
        self._finalized_files: set = set()
        self._finalize_lock = threading.Lock()
        # Track file paths: Dict[file_index] -> current_path
        self._file_paths: Dict[int, Path] = {}
        # Track used filenames to avoid collisions: Set[safe_name]
        self._used_filenames: set = set()

        # Flush mmap every N writes (reduced I/O for throughput)
        # 500 segments ~= 400 MB between flushes
        self._flush_interval = 500

        # Ensure output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _start_worker_locked(self, conn):
        worker = _DownloadWorker(conn=conn)
        worker.thread = threading.Thread(target=self._download_worker,
                                         args=(worker, self._work_queue, self._segment_map),
                                         name=f"Download-{conn.conn_id}", daemon=True)
        self._workers.append(worker)
        try:
            worker.thread.start()
        except Exception:
            self._workers.remove(worker)
            raise

    def _open_connection(self, batch, cid):
        conn = None
        registered = False
        try:
            conn = NNTPConnection(self.server_config, cid, retry_config=self.retry_config)
            with self._workers_lock:
                if not batch.accepting or self._opening is not batch:
                    return False
                self._pending_connections[cid] = conn
            if not conn.connect():
                return False
            now = time.time()
            with self._workers_lock:
                if (not batch.accepting or self._opening is not batch or
                        (batch.streaming and self._work_queue.empty())):
                    return False
                self._pending_connections.pop(cid, None)
                self._connections.append(conn)
                self._dynamic_pool.add_connection(conn)
                if batch.streaming:
                    self._start_worker_locked(conn)
                registered = True
                batch.successful += 1
                if not self.t_first_connected:
                    self.t_first_connected = now
                self.t_connected = max(self.t_connected, now)
                batch.ready.set()
                return True
        except Exception:
            logger.exception("Could not start connection %s", cid)
            return False
        finally:
            if not registered:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                with self._workers_lock:
                    self._pending_connections.pop(cid, None)
                    if conn in self._connections:
                        self._connections.remove(conn)
                        self._dynamic_pool.remove_connection(cid)

    def _reserve_connection(self, batch):
        with self._workers_lock:
            used = max(len(self._connections), len(self._workers)) + len(self._pending_connections)
            if self._opening is not batch or not batch.accepting or used >= self._max_conns:
                return None
            self._next_conn_id += 1
            cid = self._next_conn_id
            self._pending_connections[cid] = None
            return cid

    def connect(self) -> int:
        """Public pre-connect waits for the batch. download_nzb waits only for ready."""
        batch = self._opening
        if not batch.accepting:
            batch = self._opening = _Opening()
        return self._connect_batch(batch)

    def _connect_batch(self, batch):
        threads = []
        for _ in range(self._max_conns):
            cid = self._reserve_connection(batch)
            if cid is None:
                break
            t = threading.Thread(target=self._open_connection, args=(batch, cid),
                                 name=f"Connect-{cid}", daemon=True)
            try:
                t.start()
            except Exception:
                with self._workers_lock:
                    self._pending_connections.pop(cid, None)
                logger.exception("Cannot launch connection %s", cid)
                break
            threads.append(t)
        for t in threads:
            t.join()
        return batch.successful

    def _stop_opening(self):
        with self._workers_lock:
            self._opening.accepting = False
            self._opening.ready.set()
            pending = list(self._pending_connections.values())
        for conn in pending:
            if hasattr(conn, "cancel_connect"):
                conn.cancel_connect()

    def pause(self) -> None:
        """Pause download."""
        self._paused = True
        self._pause_event.clear()
        print("[ENGINE] Paused")

    def resume(self) -> None:
        """Resume download."""
        self._paused = False
        self._pause_event.set()
        print("[ENGINE] Resumed")

    def stop(self) -> None:
        """Stop download."""
        self._stop_event.set()
        self._stop_opening()
        self._running_event.clear()
        # Unblock any paused threads
        self._pause_event.set()
        print("[ENGINE] Stop requested")

    def disconnect(self) -> None:
        """Disconnect all connections."""
        self._stop_opening()
        self._running_event.clear()
        self._stop_event.set()
        self._pause_event.set()

        with self._workers_lock:
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            try:
                if conn and conn.socket:
                    conn.socket.close()
            except Exception:
                pass
        print("[ENGINE] Disconnected")

    def download_nzb(self, nzb_path: Path, only_file_indices: Optional[set] = None, *, overview=None) -> bool:
        """Download all files from NZB.

        only_file_indices: if given, download only the files whose NZB index is
        in the set. Used by the multiprocess engine to give each process a
        disjoint shard of files (they write disjoint output files, so no shared
        memory is needed).
        """
        # True when this call ended because NOT ONE connection could be opened
        # (server unreachable, credentials refused): the only fact that tells a
        # refusal from a release that is simply gone or an NZB that is not one.
        self.connect_failed = False
        # Refusal/cancellation before the first article must report zero for
        # this release, even if the previous one completed successfully.
        self._stats = TurboStatsV2()
        self.missing_articles = []
        self.missing_files.clear()
        self._file_issues.clear()
        self.spool_stats = {}
        # Check if we need to (re)connect
        # Connections may be stale from a previous download
        need_reconnect = self._needs_reconnect

        if not self._connections:
            need_reconnect = True
        elif not need_reconnect:
            # Check if existing connections are still alive
            with self._workers_lock:
                conns_snapshot = list(self._connections)
            alive_count = sum(1 for c in conns_snapshot if c and c.connected and c.socket)
            if alive_count < len(conns_snapshot) // 2:
                # More than half dead, reconnect all
                logger.info(f"[CONNECT] Only {alive_count}/{len(self._connections)} connections alive, reconnecting...")
                need_reconnect = True

        if need_reconnect and self._connections:
            self.disconnect()
        self._needs_reconnect = False
        self._stop_event.clear()
        if not self._paused:
            self._pause_event.set()
        self.t_first_connected = self.t_connected = 0.0
        self.t_first_body = self.t_first_article = self.t_last_article = self.t_files_closed = 0.0
        batch = self._opening = _Opening()
        if self._stop_event.is_set():
            self.disconnect()
            return False
        if need_reconnect:
            def open_all():
                try:
                    # A queued opener must never resurrect a stopped generation.
                    connect = self.connect
                    if getattr(connect, "__func__", None) is TurboEngineV2.connect:
                        count = self._connect_batch(batch)
                    else:
                        count = connect()
                    # Support custom/preconnected transports which register in bulk.
                    if count and not batch.successful:
                        batch.successful = count
                        if self._opening is batch and batch.accepting:
                            self.t_first_connected = self.t_connected = time.time()
                finally:
                    batch.ready.set()  # includes the all-refused case

            threading.Thread(target=open_all, name="Connect", daemon=True).start()
        else:
            self.t_first_connected = self.t_connected = time.time()
            batch.successful = len(self._connections)
            batch.ready.set()

        self.t_parse_start = time.time()
        self._parse_indices = only_file_indices
        try:
            files = self._files_from_overview(overview) if overview is not None else self._parse_nzb(nzb_path)
        except Exception:
            self.disconnect()
            raise
        finally:
            self._parse_indices = None
        self.t_parse_end = time.time()
        batch.ready.wait()
        if self._stop_event.is_set() or not batch.successful:
            self.connect_failed = not self._stop_event.is_set()
            self.disconnect()
            return False
        if not files:
            self.disconnect()
            print("Failed to parse NZB")
            return False

        # Multiprocess sharding: keep only this process's assigned files (their
        # original .index is preserved, so segment.file_index still resolves).
        if only_file_indices is not None:
            files = [f for f in files if f.index in only_file_indices]
            if not files:
                self.disconnect()
                logger.info("[SHARD] No files assigned to this shard")
                return True

        # Initialize stats
        self._stats.files_total = len(files)
        self._stats.segments_total = sum(len(f.segments) for f in files)
        # Files whose loss costs nothing to the payload (see payload_clean).
        self._recovery_files = {f.index for f in files if is_recovery_volume(f.filename)}
        # 430 "no such article": asked once more before it counts as missing
        # (ids asked twice), and the first ones that stayed missing, by
        # (file index, article number, message-id), for the log.
        self._asked_twice: Set[str] = set()

        # Reset speed tracker
        self._speed_tracker = SpeedTracker(window_seconds=3.0, alpha=0.25)

        # Reset filename tracking for this download
        self._used_filenames.clear()
        self._renamed_files.clear()
        self._finalized_files.clear()
        self._file_paths.clear()

        # === INCREMENTAL VERIFICATION SETUP ===
        # Initialize PAR2 database and verification queue if enabled
        self._verification_enabled = False
        self._par2_db = None
        self._verify_queue = None

        if self.incremental_verify and HAS_VERIFICATION and not self._benchmark:
            try:
                # Find PAR2 files in the NZB (case-insensitive)
                par2_files = [f for f in files if f.filename.lower().endswith('.par2')]
                if par2_files:
                    # Find main .par2 file (not .vol*.par2)
                    main_par2 = None
                    for pf in par2_files:
                        fname_lower = pf.filename.lower()
                        if fname_lower.endswith('.par2') and '.vol' not in fname_lower:
                            main_par2 = pf
                            break

                    if main_par2:
                        logger.info(f"[VERIFY] Found {len(par2_files)} PAR2 files, main: {main_par2.filename}")
                        # Initialize database and queue
                        self._par2_db = Par2FileDatabase()
                        # Use 4 verification threads (disk I/O bound)
                        verify_threads = min(4, max(1, self.writer_threads // 2))
                        self._verify_queue = FileVerificationQueue(
                            output_dir=self.output_dir,
                            on_result=self._on_verification_result,
                            threads=verify_threads
                        )
                        self._verification_enabled = True
                        logger.info(f"[VERIFY] Incremental verification enabled with {verify_threads} threads")
                    else:
                        logger.info("[VERIFY] No main PAR2 file found, verification disabled")
                else:
                    logger.info("[VERIFY] No PAR2 files in NZB, verification disabled")
            except Exception as e:
                logger.warning(f"[VERIFY] Failed to initialize verification: {e}")
                self._verification_enabled = False

        logger.info(f"[DOWNLOAD] Starting: {len(files)} files, {self._stats.segments_total} segments")
        logger.info(f"[DOWNLOAD] Pipeline: {len(self._connections)} connections, "
                   f"{self.decoder_threads} decoders, {self.writer_threads} writers")
        print()

        self._shutdown_evt.clear()
        self._running_event.set()

        try:
            self._size_queues()
            self._open_spool()
            # Prepare output files with memory mapping
            # Also initialize progress tracking for progressive finalization
            if self._benchmark:
                logger.info("[BENCHMARK] No file prep (decoded data is discarded; zero disk/RAM)")
            else:
                logger.info(f"[PREPARE] Preparing {len(files)} files...")
                for nzb_file in files:
                    logger.debug(f"[PREPARE] File {nzb_file.index}: '{nzb_file.filename}' ({nzb_file.size} bytes, {len(nzb_file.segments)} segments)")
                    self._prepare_file(nzb_file)
                    # Verify file handle was created
                    if nzb_file.index not in self._file_handles:
                        self._file_issue(nzb_file.index, "failed to prepare file")
                        logger.error(f"[PREPARE] FAILED to create handle for file {nzb_file.index}: '{nzb_file.filename}'")
                    else:
                        logger.debug(f"[PREPARE] OK - handle created for file {nzb_file.index}")
                    # Initialize progress tracking: [written, total]
                    self._file_progress[nzb_file.index] = [0, len(nzb_file.segments)]
                    self._file_info[nzb_file.index] = nzb_file

            # Log summary of prepared files
            logger.info(f"[PREPARE] Completed: {len(self._file_handles)} handles created for {len(files)} files")

            # Announce every file (NZB order) to an overlapped consumer.
            if self.on_file_prepared is not None and not self._benchmark:
                for nzb_file in files:
                    fpath = self._file_paths.get(nzb_file.index)
                    if fpath is None:
                        continue
                    try:
                        self.on_file_prepared(nzb_file.index, fpath, nzb_file.size)
                    except Exception as e:
                        logger.debug(f"on_file_prepared error: {e}")

            # Build work queue and segment map
            work_queue: Queue[NZBSegment] = _WorkQueue()
            segment_map: Dict[str, NZBSegment] = {}
            for f in self._download_order(files):
                for seg in f.segments:
                    work_queue.put(seg)
                    segment_map[seg.message_id] = seg
            self._work_queue = work_queue
            self._segment_map = segment_map
            with self._inflight_lock:
                self._inflight_base = 0
            with self._workers_lock:
                self._blocked_retired = 0.0

            # Finalizers: close / rename / announce completed files
            self._finalize_q = SimpleQueue()
            self._finalizers = []
            if not self._benchmark:
                for i in range(max(1, int(self.finalizer_threads))):
                    t = threading.Thread(target=self._finalizer_worker, args=(self._finalize_q,),
                                         name=f"Finalizer-{i}", daemon=True)
                    t.start(); self._finalizers.append(t)

            # Writer threads (consumers)
            writer_threads = []
            for i in range(self.writer_threads):
                t = threading.Thread(target=self._writer_worker, name=f"Writer-{i}", daemon=True)
                t.start(); writer_threads.append(t)

            # Decoder threads
            decoder_threads = []
            for i in range(self.decoder_threads):
                t = threading.Thread(target=self._decoder_worker, name=f"Decoder-{i}", daemon=True)
                t.start(); decoder_threads.append(t)

            # Opening and registration share this lock. Every accepted socket
            # is either in this initial snapshot or starts its own worker later.
            with self._workers_lock:
                self._workers = []
                workers_snapshot = list(self._connections)
                batch.streaming = True
                for conn in workers_snapshot:
                    self._start_worker_locked(conn)

            # Controller (depth AIMD + dynamic pool)
            controller = threading.Thread(target=self._controller_worker, name="Controller", daemon=True)
            controller.start()

            # Progress reporter
            progress_done = threading.Event()
            progress_thread = threading.Thread(target=self._progress_reporter, args=(progress_done,),
                                               name="Progress", daemon=True)
            progress_thread.start()
            logger.info(f"[THREADS] Pools started: {len(workers_snapshot)} workers, "
                        f"{self.decoder_threads} decoders, {self.writer_threads} writers")

            # Benchmark mode: keep re-queuing the segments so the download runs
            # continuously (for a fixed measurement window) instead of finishing.
            if self._benchmark:
                _bench_segs = list(segment_map.values())
                def _bench_refill():
                    while self._running_event.is_set() and not self._stop_event.is_set():
                        with self._workers_lock:
                            nworkers = max(1, len(self._workers))
                        if work_queue.qsize() < nworkers * 80:
                            for s in _bench_segs:
                                work_queue.put(s)
                        time.sleep(0.3)
                threading.Thread(target=_bench_refill, name="BenchRefill", daemon=True).start()

            # Wait for completion: queue drained AND nothing in flight AND workers
            # exited. Polled every 20 ms (a 1 s sleep here cost up to a second
            # per download — 10%+ of a 7 s transfer). There is NO wall-clock
            # cap: a long download is fine as long as it progresses; only
            # `stall_timeout` seconds WITHOUT any progress give up.
            phase_start = time.monotonic()
            last_progress_t = phase_start
            last_count = -1
            seen_complete = False
            while not self._stop_event.wait(0.02):
                with self._workers_lock:
                    alive = sum(1 for w in self._workers if w.thread and w.thread.is_alive())
                complete = self._download_complete(work_queue)
                if complete and alive == 0:
                    break
                # "Queue empty, nothing in flight" is read in two steps, so one
                # reading can be wrong while a connection hands articles back:
                # act on it only when two readings 20 ms apart agree.
                complete, seen_complete = (complete and seen_complete), complete
                if complete:
                    # queue idle; let stragglers finish their current read
                    with self._workers_lock:
                        for w in self._workers:
                            w.retire.set()
                with self._lock:
                    count = (self._stats.segments_downloaded + self._stats.missing
                             + self._stats.errors)
                now = time.monotonic()
                if count != last_count or not self._pause_event.is_set():
                    last_count = count
                    last_progress_t = now          # progressing, or paused by the user
                elif now - last_progress_t > self.stall_timeout:
                    logger.error(f"[THREADS] No progress for {self.stall_timeout:.0f}s "
                                 f"(inflight={self._inflight}, qsize={work_queue.qsize()}, "
                                 f"alive={alive}) — giving up")
                    with self._workers_lock:
                        for w in self._workers:
                            w.retire.set()
                    break
            logger.info(f"[THREADS] Download phase done in {time.monotonic() - phase_start:.2f}s "
                        f"(inflight={self._inflight}, qsize={work_queue.qsize()})")

            self._stop_opening()
            # Stop the controller (it waits on this event, so it wakes at once).
            self._shutdown_evt.set()
            controller.join(timeout=5)

            # Drain the pipeline IN ORDER: decoders first, then writers. Each
            # stage is joined until it has really finished (a decoder-bound
            # machine can still have a large backlog here) — only a STOP request
            # cuts the wait short. Workers exit on their poison pill or on stop,
            # never because a queue happened to be empty for a moment.
            logger.info("[SHUTDOWN] Sending poison pills to decoders...")
            for _ in range(self.decoder_threads):
                self._put_stop_aware(self._raw_queue, None)
            logger.info("[SHUTDOWN] Waiting for decoder threads...")
            self._join_stage(decoder_threads, "Decoder")
            logger.info("[SHUTDOWN] All decoder threads done")

            logger.info("[SHUTDOWN] Sending poison pills to writers...")
            for _ in range(self.writer_threads):
                self._put_stop_aware(self._write_queue, None)
            logger.info("[SHUTDOWN] Waiting for writer threads...")
            self._join_stage(writer_threads, "Writer")
            logger.info("[SHUTDOWN] All writer threads done")

            # Every article is written: let the finalizers finish the files
            # they were handed (each waits for its file to be on disk).
            # Missing articles never advanced the written count. Close these
            # files through the same bounded pool, after the last writer.
            if self._finalizers and not self._stop_event.is_set():
                for nzb_file in files:
                    if nzb_file.index in self._file_progress:
                        self._finalize_q.put(nzb_file)
            finalizers, self._finalizers = self._finalizers, []
            for _ in finalizers:
                self._finalize_q.put(None)
            self._join_stage(finalizers, "Finalizer")

            self._running_event.clear()
            progress_done.set()
            progress_thread.join()

            # Finalize any remaining files (not already finalized progressively)
            with self._file_handles_lock:
                remaining_indices = set(self._file_handles.keys())
            for nzb_file in files:
                if nzb_file.index in remaining_indices:
                    self._finalize_file(nzb_file)

            self.t_files_closed = time.time()

            # Clear tracking dicts
            self._file_progress.clear()
            self._file_info.clear()

            # Every file is closed: stop the spool's disk thread, free its RAM.
            self._close_spool()

            # === WAIT FOR VERIFICATION COMPLETION ===
            verification_results = []
            if self._verification_enabled and self._verify_queue is not None:
                try:
                    logger.info("[VERIFY] Waiting for pending verifications...")
                    verification_results = self._verify_queue.wait_for_all(timeout=300)

                    # Log verification summary
                    verified_count = sum(1 for r in verification_results if r.status == FileVerificationStatus.VERIFIED)
                    damaged_count = sum(1 for r in verification_results if r.status == FileVerificationStatus.DAMAGED)
                    skipped_count = sum(1 for r in verification_results if r.status == FileVerificationStatus.SKIPPED)
                    error_count = sum(1 for r in verification_results if r.status == FileVerificationStatus.ERROR)

                    logger.info(f"[VERIFY] Summary: verified={verified_count}, damaged={damaged_count}, "
                               f"skipped={skipped_count}, errors={error_count}")

                    if damaged_count > 0:
                        logger.warning(f"[VERIFY] {damaged_count} file(s) failed verification - may need PAR2 repair")
                        for r in verification_results:
                            if r.status == FileVerificationStatus.DAMAGED:
                                logger.warning(f"[VERIFY]   - {r.filename}")

                except Exception as e:
                    logger.error(f"[VERIFY] Error waiting for verifications: {e}")

            # === CLEANUP VERIFICATION RESOURCES ===
            if self._verify_queue is not None:
                try:
                    self._verify_queue.shutdown(wait=False)
                except Exception as e:
                    logger.debug(f"[VERIFY] Cleanup error: {e}")
                self._verify_queue = None

            if self._par2_db is not None:
                try:
                    self._par2_db.clear()
                except Exception as e:
                    logger.debug(f"[VERIFY] DB cleanup error: {e}")
                self._par2_db = None

            self._verification_enabled = False

            # Final stats
            logger.info(f"[STATS] Downloaded: {self._stats.segments_downloaded}/{self._stats.segments_total}")
            logger.info(f"[STATS] Decoded: {self._stats.segments_decoded}")
            logger.info(f"[STATS] Written: {self._stats.segments_written}")
            logger.info(f"[STATS] Errors: {self._stats.errors}")
            logger.info(f"[STATS] Files completed: {self._stats.files_completed}/{self._stats.files_total}")

            # Return True if most segments succeeded (allow some missing)
            success_rate = self._stats.segments_written / max(1, self._stats.segments_total)
            success = success_rate >= 0.95
            # A shard may own only the recovery volumes. Their absence does
            # not invalidate a fully checked payload in the other shards.
            if not success and self._stats.missing_recovery and self.payload_clean:
                success = True
            logger.info(f"[STATS] Success rate: {success_rate*100:.1f}%, returning {success}")

            # Mark that connections should be refreshed for next download
            # (servers often close idle connections between downloads)
            self._needs_reconnect = True

            return success

        except KeyboardInterrupt:
            print("\n\nCancelled by user")
            self._running_event.clear()
            self._needs_reconnect = True
            # Cleanup verification resources on cancel
            if self._verify_queue is not None:
                try:
                    self._verify_queue.shutdown(wait=False)
                except Exception:
                    pass
                self._verify_queue = None
            if self._par2_db is not None:
                try:
                    self._par2_db.clear()
                except Exception:
                    pass
                self._par2_db = None
            self._verification_enabled = False
            return False
        finally:
            self._stop_opening()
            # Left this way only when the download was cut short (an exception,
            # Ctrl+C): release the finalizer threads instead of leaking them.
            leftover, self._finalizers = self._finalizers, []
            for _ in leftover:
                self._finalize_q.put(None)
            self._close_spool()

    def _size_queues(self) -> None:
        """Bound the two hand-off queues for the RAM that is free now: the
        configured article counts, cut when they would hold too much of it."""
        from .ram_spool import queue_caps
        self.raw_queue_size, self.write_queue_size = queue_caps(*self._queue_config)
        self._raw_queue.maxsize = self.raw_queue_size
        self._write_queue.maxsize = self.write_queue_size

    # ------------------------------------------------------------------
    # RAM spool lifecycle
    # ------------------------------------------------------------------
    def _open_spool(self) -> None:
        self._spool = None
        self.spool_stats = {}
        if not self.ram_spool or self._benchmark:
            return
        try:
            from .ram_spool import RamSpool, default_budget, chunk_for_budget
            budget = (self.spool_budget_bytes
                      or self.ram_buffer_mb * 1024 * 1024
                      or default_budget())
            chunk = self.spool_chunk
            if not chunk:
                # A chunk is also the step of on_file_progress: never coarser
                # than the granularity an overlapped consumer asked for.
                # The spool needs four chunks. Honour small explicit budgets
                # by shrinking a chunk before the spool enforces that minimum.
                chunk = min(chunk_for_budget(budget), (budget // (4 * 4096)) * 4096)
                gran = max(4096, (int(self.progress_granularity) // 4096) * 4096)
                if self.on_file_progress is not None and gran < chunk:
                    chunk = gran
                chunk = max(4096, chunk)
            self._spool = RamSpool(budget_bytes=budget, chunk=chunk,
                                   on_progress=self._spool_progress)
            logger.info(f"[SPOOL] RAM spool: budget {self._spool.budget / 1048576:.0f} MB, "
                        f"chunk {self._spool.chunk / 1048576:.2f} MB")
        except Exception as e:
            logger.warning(f"[SPOOL] unavailable ({e}) - using the legacy write path")
            self._spool = None

    def spool_usage(self) -> Tuple[int, int]:
        """(bytes held in RAM by the spool right now, its budget) — (0, 0)
        when no download is running or the spool is not used."""
        spool = self._spool
        if spool is None:
            return (0, 0)
        try:
            return (int(spool.ram_in_use), int(spool.budget))
        except Exception:
            return (0, 0)

    def _spool_progress(self, file_idx, n: int) -> None:
        cb = self.on_file_progress
        if cb is not None:
            try:
                cb(file_idx, n)
            except Exception as e:
                logger.debug(f"on_file_progress error: {e}")

    def _close_spool(self) -> None:
        spool = self._spool
        if spool is None:
            return
        self.spool_stats = {
            "disk_closes": spool.disk_closes, "disk_close_us": spool.disk_close_us,
            "disk_close_max_us": spool.disk_close_max_us,
            "disk_bytes": spool.disk_bytes, "disk_calls": spool.disk_calls,
            "disk_write_us": spool.disk_write_us, "disk_write_max_us": spool.disk_write_max_us,
            "budget": spool.budget, "chunk": spool.chunk, "ram_peak": spool.ram_peak,
            "bytes_spooled": spool.bytes_spooled, "forced_flushes": spool.forced_flushes,
            "patched_bytes": spool.patched_bytes,
        }
        self._spool = None
        try:
            spool.shutdown()
        except Exception as e:
            logger.debug(f"[SPOOL] shutdown error: {e}")
        logger.info(f"[SPOOL] peak RAM {spool.ram_peak / 1048576:.0f} MB of "
                    f"{spool.budget / 1048576:.0f} MB, {spool.bytes_spooled / 1048576:.0f} MB written, "
                    f"{spool.forced_flushes} forced flush(es), {spool.patched_bytes} byte(s) patched")
        logger.info("[SPOOL] last article to files closed %.3fs, writes=%d mean=%.2fms max=%.2fms",
                    max(0, self.t_files_closed - self.t_last_article) if self.t_last_article else 0,
                    spool.disk_calls, spool.disk_write_us / max(1, spool.disk_calls) / 1000,
                    spool.disk_write_max_us / 1000)
        logger.info("[SPOOL] closes=%d mean=%.2fms max=%.2fms", spool.disk_closes,
                    spool.disk_close_us / max(1, spool.disk_closes) / 1000,
                    spool.disk_close_max_us / 1000)
        if spool.forced_flushes:
            logger.warning("[SPOOL] the RAM budget was too small for this download's disorder "
                           "(some chunks were written early and patched): raise turbo.ram_buffer_gb")

    def _download_worker(self, worker: '_DownloadWorker', work_queue: Queue,
                         segment_map: Dict[str, NZBSegment]) -> None:
        """Network I/O worker: stream bodies via a live, adjustable pipeline.

        Reconnects and continues on a pipeline desync (in-flight ids already
        requeued by fetch_streaming). Retires gracefully when worker.retire is
        set (scale-down).
        """
        conn = worker.conn
        local = {"bytes": 0, "segs": 0, "errors": 0, "missing": 0, "missing_rec": 0, "n": 0}
        recovery_files = getattr(self, "_recovery_files", ())
        perf = time.perf_counter

        # In-flight accounting is the worker's own counter (no engine-wide lock
        # on the per-article path). Counted BEFORE the article leaves the queue
        # and released AFTER it is handed back, so work is never "nowhere".
        def get_next_id():
            worker.inflight += 1
            try:
                seg = work_queue.get_nowait()
            except Empty:
                worker.inflight -= 1
                return None
            return seg.message_id

        def resolve(msg_id: str, data: Optional[bytes]):
            now = time.time()
            if not self.t_first_body or (data and not self.t_first_article):
                with self._lock:
                    if not self.t_first_body:
                        self.t_first_body = getattr(conn, "first_body_at", 0.0) or now
                    if data and not self.t_first_article:
                        self.t_first_article = now
            self.t_last_article = now
            segment = segment_map.get(msg_id)
            if segment and data:
                if self._asked_twice and msg_id in self._asked_twice:
                    with self._lock:               # the second request found it
                        self._stats.missing_recovered += 1
                local["bytes"] += len(data)
                local["segs"] += 1
                # Time spent in this put = downstream (decode/disk) back-pressure:
                # the one figure that tells "the app is the limit" from "the
                # line is" (see backpressure_seconds).
                worker.put_t0 = _t0 = perf()
                self._put_stop_aware(self._raw_queue, (segment, data))
                worker.blocked += perf() - _t0
                worker.put_t0 = 0.0
            elif data is None:
                # 430 missing article: normal (PAR2-repairable), NOT an error —
                # errors feed the AIMD error rate and would throttle the
                # pipeline for no networking reason.
                if segment is not None and self._ask_again(segment, work_queue):
                    pass                           # one more request before it counts
                else:
                    local["missing"] += 1
                    if segment is not None:
                        self._file_issue(segment.file_index, "missing article after retry")
                        if segment.file_index in recovery_files:
                            local["missing_rec"] += 1
                        if len(self.missing_articles) < 16:
                            info = self._file_info.get(segment.file_index)
                            if info:
                                self.missing_files[segment.file_index] = (info.filename[:512], len(info.segments))
                            self.missing_articles.append(
                                (segment.file_index, segment.number, msg_id))
            else:
                local["errors"] += 1
            local["n"] += 1
            if local["n"] >= 5:
                with self._lock:
                    self._stats.bytes_downloaded += local["bytes"]
                    self._stats.segments_downloaded += local["segs"]
                    self._stats.errors += local["errors"]
                    self._stats.missing += local["missing"]
                    self._stats.missing_recovery += local["missing_rec"]
                local["bytes"] = local["segs"] = local["errors"] = 0
                local["missing"] = local["missing_rec"] = local["n"] = 0

        def on_data(msg_id: str, data: Optional[bytes]):
            # Released only once the article has been handed on (or queued
            # again): until then it is still this worker's.
            try:
                resolve(msg_id, data)
            finally:
                worker.inflight -= 1

        def requeue(ids):
            segs = [s for s in (segment_map.get(mid) for mid in ids) if s is not None]
            put_front = getattr(work_queue, "put_front", None)
            if put_front is not None:
                put_front(segs)          # oldest work first (see _WorkQueue)
            else:
                for seg in segs:
                    work_queue.put(seg)
            worker.inflight -= len(ids)

        def on_result(success: bool, rt_ms: float):
            self._dynamic_pool.record_result(conn.conn_id, success, rt_ms)

        def depth_provider():
            if self._adaptive_pipeline:
                return self._adaptive_pipeline.depth
            return self.pipeline_depth

        try:
            while not self._stop_event.is_set() and not worker.retire.is_set():
                try:
                    conn.fetch_streaming(
                        get_next_id, on_data, depth_provider, requeue,
                        pause_event=self._pause_event,
                        stop_flag=lambda: self._stop_event.is_set(),
                        on_result=on_result,
                        retire_flag=lambda: worker.retire.is_set(),
                    )
                    break  # normal return: queue drained, or stop/retire requested
                except PipelineError as e:
                    if self._stop_event.is_set() or worker.retire.is_set():
                        break
                    logger.warning(f"{threading.current_thread().name}: "
                                   f"pipeline desync, reconnecting: {e}")
                    if not conn.connect():
                        logger.error(f"{threading.current_thread().name}: "
                                     f"reconnect failed; retiring connection")
                        break
        finally:
            # flush remaining local stats (incl. telemetry put-block time)
            with self._lock:
                self._stats.bytes_downloaded += local["bytes"]
                self._stats.segments_downloaded += local["segs"]
                self._stats.errors += local["errors"]
                self._stats.missing += local["missing"]
                self._stats.missing_recovery += local["missing_rec"]
            self._dynamic_pool.remove_connection(conn.conn_id)
            try:
                conn.close()
            except Exception:
                pass
            with self._workers_lock:
                sent = getattr(conn, "first_body_at", 0.0)
                if sent and (not self.t_first_body or sent < self.t_first_body):
                    self.t_first_body = sent
                self._blocked_retired += worker.blocked     # same lock as the readers:
                worker.blocked = 0.0                        # counted once, never twice
                if worker in self._workers:
                    self._workers.remove(worker)
                if conn in self._connections:
                    self._connections.remove(conn)

    def _ask_again(self, segment: 'NZBSegment', work_queue) -> bool:
        """The server answered 430 for this article. The first time, put it
        back at the end of the queue (another connection, a moment later) and
        return True; the second time return False: it is missing.

        A 430 costs a few bytes, so asking twice is nearly free, and it tells a
        server that had a passing failure from an article that is not there."""
        mid = segment.message_id
        with self._lock:
            if mid in self._asked_twice:
                return False
            self._asked_twice.add(mid)
        work_queue.put(segment)
        return True

    def _download_order(self, files: List['NZBFile']) -> List['NZBFile']:
        """``files`` with the ``first_files`` moved to the front, in the order
        they were asked for. Names are compared without their folder and
        without case; a name that matches nothing changes nothing."""
        if not self.first_files:
            return files

        def key(name) -> str:
            return str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()

        rank = {}
        for i, name in enumerate(self.first_files):
            rank.setdefault(key(name), i)
        late = len(rank)
        return [f for _r, _i, f in sorted(
            ((rank.get(key(f.filename), late), i, f) for i, f in enumerate(files)),
            key=lambda t: (t[0], t[1]))]

    def backpressure_seconds(self) -> float:
        """Total time the download workers have spent waiting to hand an
        article to the decoders, hand-offs in progress included. It only grows
        when something behind the network (decoding, the RAM buffer, the
        scratch disk) cannot keep up: divided by (elapsed x connections) it is
        the share of the time the application itself held the download back."""
        now = time.perf_counter()
        with self._workers_lock:
            live = 0.0
            for w in self._workers:
                t0 = w.put_t0
                live += w.blocked + ((now - t0) if t0 else 0.0)
            return self._blocked_retired + live

    def _join_stage(self, threads: List[threading.Thread], label: str) -> None:
        """Join a pipeline stage for as long as it takes; give up only once a
        stop was requested (then allow a short grace period and move on)."""
        grace_deadline = None
        for i, t in enumerate(threads):
            while t.is_alive():
                t.join(timeout=0.1)
                if t.is_alive() and self._stop_event.is_set():
                    if grace_deadline is None:
                        grace_deadline = time.monotonic() + 5.0
                    if time.monotonic() > grace_deadline:
                        logger.warning(f"[SHUTDOWN] {label} thread {i} still alive after stop")
                        break

    def _put_stop_aware(self, q: Queue, item) -> bool:
        """Blocking queue put that stays stop-responsive.

        Blocks in short slices and gives up (drops the item) once stop is
        requested, so a producer can never deadlock on a full queue whose
        consumers have already exited during shutdown.
        """
        while True:
            try:
                q.put(item, timeout=0.25)
                return True
            except Full:
                if self._stop_event.is_set():
                    return False

    @property
    def _inflight(self) -> int:
        """Articles taken from the work queue and not resolved yet."""
        with self._workers_lock:
            held = sum(w.inflight for w in self._workers)
        return self._inflight_base + held

    @_inflight.setter
    def _inflight(self, value: int) -> None:
        self._inflight_base = int(value)

    def _inflight_inc(self) -> None:
        with self._inflight_lock:
            self._inflight_base += 1

    def _inflight_dec(self, n: int = 1) -> None:
        with self._inflight_lock:
            self._inflight_base -= n

    def _spawn_worker(self) -> bool:
        """Create + connect a new connection and start a worker for it."""
        batch = self._opening
        cid = self._reserve_connection(batch)
        return cid is not None and self._open_connection(batch, cid)

    def _retire_dead_workers(self) -> int:
        """Retire workers whose connection the health tracker has marked DEAD.

        They drain and exit; backlog-driven scale-up replaces them (bounded by
        the provider cap). Returns the number newly retired.
        """
        dead = set(self._dynamic_pool.dead_conn_ids())
        if not dead:
            return 0
        retired = 0
        with self._workers_lock:
            for w in self._workers:
                if w.conn.conn_id in dead and not w.retire.is_set():
                    w.retire.set()
                    retired += 1
        if retired:
            logger.info(f"[POOL] Retiring {retired} unhealthy connection(s)")
        return retired

    def _scale_up(self, count: int) -> None:
        """Background spawner: connect() blocks (and can retry with backoff for
        30s+), so scale-up must never run on the controller thread — it also
        drives the 1.5s depth-AIMD loop."""
        batch = self._opening
        for _ in range(count):
            if self._stop_event.is_set() or self._opening is not batch or not batch.accepting:
                break
            if not self._spawn_worker():
                break

    def _apply_scale(self, rec: int) -> None:
        if rec > 0:
            with self._workers_lock:
                t = self._scale_up_thread
                if t is not None and t.is_alive():
                    return  # previous scale-up still connecting — don't stack
                t = threading.Thread(target=self._scale_up, args=(rec,),
                                     name="PoolScaleUp", daemon=True)
                self._scale_up_thread = t
            t.start()
        elif rec < 0:
            n = -rec
            with self._workers_lock:
                # retire the most recently added, non-retired workers
                for w in reversed(self._workers):
                    if n <= 0:
                        break
                    if not w.retire.is_set():
                        w.retire.set()
                        n -= 1
            logger.info(f"[POOL] Scaled down: retiring {(-rec) - n} connection(s)")

    def _controller_worker(self) -> None:
        """Adapt depth (fast, throughput-AIMD) and pool size (slow, backlog+health)."""
        tick = 0.5
        depth_interval = 1.5
        pool_interval = 10.0
        next_depth = depth_interval
        next_pool = pool_interval
        elapsed = 0.0
        prev_dl = 0
        prev_err = 0

        while self._running_event.is_set() and not self._stop_event.is_set():
            self._pause_event.wait()
            if self._shutdown_evt.wait(tick):      # download phase over: leave at once
                break
            elapsed += tick

            if self._adaptive_pipeline and elapsed >= next_depth:
                next_depth = elapsed + depth_interval
                with self._lock:
                    dl = self._stats.segments_downloaded
                    err = self._stats.errors
                d_dl = dl - prev_dl
                d_err = err - prev_err
                prev_dl, prev_err = dl, err
                err_rate = (d_err / (d_dl + d_err)) if (d_dl + d_err) > 0 else 0.0
                self._adaptive_pipeline.record_throughput(self._speed_tracker.speed_mbps)
                self._adaptive_pipeline.adjust(error_rate=err_rate)

            if elapsed >= next_pool and self._work_queue is not None:
                next_pool = elapsed + pool_interval
                # Rotate out connections the health tracker marked DEAD;
                # backlog-driven scale-up replaces them on a later tick.
                self._retire_dead_workers()
                backlog = self._work_queue.qsize()
                with self._workers_lock:
                    active = len(self._workers)
                rec = self._dynamic_pool.get_scale_recommendation(backlog, active)
                # Don't pile new connections onto a struggling server.
                if rec > 0 and self._dynamic_pool.healthy_count() < active // 2:
                    rec = 0
                if rec != 0:
                    self._apply_scale(rec)
                    if self._adaptive_pipeline:
                        self._adaptive_pipeline.reset_baseline()
                logger.debug(f"[POOL] {self._dynamic_pool.get_pool_status()}")

    def _download_complete(self, work_queue: Queue) -> bool:
        """Done when nothing queued and nothing dispensed-but-unresolved."""
        return work_queue.empty() and self._inflight == 0

    def _decoder_worker(self) -> None:
        """
        Decoder worker - ONLY CPU work.

        Takes raw data from raw_queue, decodes yEnc,
        puts decoded data in write_queue.
        """
        local_bytes = 0
        local_segs = 0
        local_errors = 0
        local_unverified = 0
        update_counter = 0

        while True:
            # Check for stop request
            if self._stop_event.is_set():
                break

            # Wait if paused
            self._pause_event.wait()

            try:
                # Short timeout for responsiveness
                item = self._raw_queue.get(timeout=0.05)
            except Empty:
                # Flush stats periodically even when idle
                if update_counter > 0:
                    with self._lock:
                        self._stats.bytes_decoded += local_bytes
                        self._stats.segments_decoded += local_segs
                    local_bytes = 0
                    local_segs = 0
                    update_counter = 0
                # An empty queue is NOT the end: exit only on the poison pill
                # (sent once the download workers are done) or on stop.
                continue

            # Poison pill
            if item is None:
                break

            segment, raw_data = item

            try:
                # Decode yEnc (CPU-intensive, but GIL-free with native module)
                result = self._decoder.decode(raw_data)

                # Clear raw data immediately to free RAM
                del raw_data

                if result and result.valid and result.begin > 0:
                    # Pass yEnc filename for obfuscated file detection
                    yenc_name = result.filename if result.filename else None
                    decoded_seg = DecodedSegment(
                        file_index=segment.file_index,
                        position=result.begin - 1,
                        data=result.data,
                        yenc_filename=yenc_name,
                        file_size=result.size
                    )
                    local_bytes += len(result.data)
                    local_segs += 1
                    if not result.crc_checked:
                        local_unverified += 1
                    # Put in write queue (stop-aware: never deadlocks shutdown)
                    self._put_stop_aware(self._write_queue, decoded_seg)
                    del decoded_seg  # Clear local reference
                else:
                    local_errors += 1
                    self._file_issue(segment.file_index, "invalid article or CRC")

                del result  # Clear decoder result

            except Exception as e:
                local_errors += 1
                self._file_issue(segment.file_index, "decoder failure")

            del item  # Clear item reference
            self._raw_queue.task_done()
            update_counter += 1

            # Update stats frequently
            if update_counter >= 10:
                with self._lock:
                    self._stats.bytes_decoded += local_bytes
                    self._stats.segments_decoded += local_segs
                local_bytes = 0
                local_segs = 0
                update_counter = 0

        # Final update
        with self._lock:
            self._stats.bytes_decoded += local_bytes
            self._stats.segments_decoded += local_segs
            self._stats.errors += local_errors
            self._stats.crc_unverified += local_unverified

    @property
    def download_clean(self) -> bool:
        """True when the last download is PROVEN intact by the transfer itself:
        every article of the NZB was written, none was missing (430), nothing
        errored (CRC mismatch, decode or write failure), and every article
        carried a CRC that was checked. Lets post-processing skip the PAR2 pass.
        Deliberately conservative — any doubt means False."""
        with self._lock:
            s = self._stats
            return (s.segments_total > 0
                    and not self._file_issues
                    and s.segments_written == s.segments_total
                    and s.errors == 0
                    and s.missing == 0
                    and s.crc_unverified == 0)

    @property
    def payload_clean(self) -> bool:
        """True when the DATA is proven intact even though the download is not
        ``download_clean``: every article that failed to arrive belongs to a
        PAR2 recovery volume, and everything else was written and CRC-checked.
        The recovery set is then merely less able to repair something that
        needs no repair, so the full PAR2 pass can still be skipped."""
        with self._lock:
            s = self._stats
            return (s.segments_total > 0
                    and 0 <= s.missing_recovery == s.missing
                    and self._file_issues.keys() <= getattr(self, "_recovery_files", set())
                    and s.segments_written == s.segments_total - s.missing
                    and s.errors == 0
                    and s.crc_unverified == 0)

    def _writer_worker(self) -> None:
        """
        Writer worker - ONLY disk I/O.

        Takes decoded data from write_queue, writes to disk.
        Uses memory-mapped files for efficiency.
        """
        local_bytes = 0
        local_segs = 0
        local_errors = 0
        update_counter = 0

        while True:
            # Check for stop request
            if self._stop_event.is_set():
                break

            # Wait if paused
            self._pause_event.wait()

            try:
                # Short timeout for responsiveness
                item = self._write_queue.get(timeout=0.05)
            except Empty:
                # Flush stats periodically even when idle
                if update_counter > 0:
                    with self._lock:
                        self._stats.bytes_written += local_bytes
                        self._stats.segments_written += local_segs
                    local_bytes = 0
                    local_segs = 0
                    update_counter = 0
                # An empty queue is NOT the end (a slow decoder may still hold a
                # backlog): exit only on the poison pill — sent after every
                # decoder has finished — or on stop. Exiting here on a
                # momentarily empty queue silently dropped segments on
                # decoder-bound machines.
                continue

            # Poison pill
            if item is None:
                break

            # Benchmark mode: discard decoded data (no disk, no RAM), count only.
            if self._benchmark:
                local_bytes += len(item.data)
                local_segs += 1
                update_counter += 1
                if update_counter >= 50:
                    with self._lock:
                        self._stats.bytes_written += local_bytes
                        self._stats.segments_written += local_segs
                    local_bytes = local_segs = update_counter = 0
                del item
                continue

            try:
                file_idx = item.file_index

                # === OBFUSCATED FILE RENAMING ===
                # If we got a real filename from yEnc header, store it for later rename
                if item.yenc_filename and file_idx not in self._renamed_files:
                    with self._rename_lock:
                        if file_idx not in self._renamed_files:
                            self._renamed_files[file_idx] = item.yenc_filename

                handle = self._file_handles.get(file_idx)     # atomic; no lock per article
                if handle is None:
                    logger.warning(f"[WRITER] No file handle for file_idx={file_idx}, segment dropped!")
                    local_errors += 1
                    self._file_issue(file_idx, "missing file handle")
                    continue
                if len(handle) < 9:                     # tolerate legacy short handles
                    with self._file_locks[file_idx]:
                        if len(handle) < 9:
                            handle.extend([0] * (9 - len(handle)))
                report_progress = -1                    # contiguous watermark to announce
                pos = item.position
                data = item.data
                data_len = len(data)
                file_size = handle[2]

                # Skip writes for zero-size files (dummy handles)
                if file_size == 0:
                    logger.debug(f"[WRITER] Skipping write for zero-size file {file_idx}")
                    local_segs += 1  # Count as success for progress
                    # Still track progress for finalization
                    self._advance_file_progress(file_idx)
                    continue

                end = pos + data_len
                if end > file_size and item.file_size >= end:
                    # The NZB understated this file (its per-article sizes are
                    # only hints); the yEnc header says the file really is this
                    # long. Grow the allocation instead of dropping the data.
                    with self._file_locks[file_idx]:
                        if item.file_size > handle[2]:
                            try:
                                if handle[1] is not None:
                                    handle[1].resize(item.file_size)
                                handle[2] = item.file_size
                            except Exception as e:
                                logger.warning(f"[WRITER] cannot grow file {file_idx}: {e}")
                        file_size = handle[2]

                if handle[0] is _SPOOLED and (end <= 2 * file_size + _SPOOL_SLACK
                                              or item.file_size >= end):
                    # RAM spool: memcpy into the file's RAM chunk; the spool's
                    # disk thread writes complete chunks in file order. The
                    # contiguous-progress reports come from the spool, once the
                    # bytes are really on disk.
                    spool = self._spool
                    if spool is None:
                        raise OSError("RAM spool is closed")
                    spool.write(file_idx, pos, data)
                    with self._file_locks[file_idx]:
                        self._note_segment(handle, item.file_size, end)
                    local_bytes += data_len
                    local_segs += 1
                    if self.on_first_bytes is not None:
                        self._track_first_bytes(file_idx, pos, data_len)
                    self._advance_file_progress(file_idx)
                elif end <= file_size:
                    if self.write_through:
                        # WriteThrough mode: direct file write (DyMaxIO compatible)
                        f = handle[0]
                        with self._file_locks[file_idx]:
                            f.seek(pos)
                            if f.write(data) != data_len:
                                raise OSError("short scratch write")
                            self._note_segment(handle, item.file_size, end)
                            if self.on_file_progress is not None:
                                report_progress = self._advance_watermark(handle, pos, end)
                        local_bytes += data_len
                        local_segs += 1
                    else:
                        # mmap mode: fast memory-mapped write
                        mm = handle[1]
                        if mm:
                            with self._file_locks[file_idx]:
                                mm[pos:pos + data_len] = data
                                write_count = self._note_segment(handle, item.file_size, end)
                                if self.on_file_progress is not None:
                                    report_progress = self._advance_watermark(handle, pos, end)
                                # Periodic flush
                                if write_count % self._flush_interval == 0:
                                    mm.flush()
                            local_bytes += data_len
                            local_segs += 1

                    if report_progress >= 0:
                        try:
                            self.on_file_progress(file_idx, report_progress)
                        except Exception as e:
                            logger.debug(f"on_file_progress error: {e}")

                    # === FLUX-TENDU: EARLY FIRST-BYTES HOOK ===
                    # Fire on_first_bytes once the contiguous first >=64 KB from
                    # offset 0 are on disk, so a StreamingRouter can probe early.
                    if self.on_first_bytes is not None:
                        self._track_first_bytes(file_idx, pos, data_len)

                    # === PROGRESSIVE FILE FINALIZATION ===
                    # Track progress and auto-finalize when file is complete
                    self._advance_file_progress(file_idx)
                else:
                    logger.warning(f"[WRITER] Position out of bounds: pos={pos}, data_len={data_len}, file_size={file_size}")
                    local_errors += 1
                    self._file_issue(file_idx, "out-of-bounds write")
                    # A dropped segment still advances progress — otherwise the
                    # file never reaches its segment total and the mmap handle
                    # is only released at shutdown (unbounded RAM growth).
                    self._advance_file_progress(file_idx)

                # Clear reference to release memory immediately
                del item
                del data

            except Exception as e:
                local_errors += 1
                self._file_issue(item.file_index, "write failure")
                logger.warning(f"[WRITER] Error writing segment: {e}")

            self._write_queue.task_done()
            update_counter += 1

            # Update stats frequently
            if update_counter >= 5:
                with self._lock:
                    self._stats.bytes_written += local_bytes
                    self._stats.segments_written += local_segs
                    self._stats.errors += local_errors
                local_bytes = 0
                local_segs = 0
                local_errors = 0
                update_counter = 0

        # Final update
        with self._lock:
            self._stats.bytes_written += local_bytes
            self._stats.segments_written += local_segs
            self._stats.errors += local_errors

    @staticmethod
    def _note_segment(handle: List, yenc_size: int, end: int) -> int:
        """Record one written article (file lock held). Returns the number of
        articles written to this file so far.

        handle[3] = articles written, handle[5] = highest byte written,
        handle[4] = the whole-file size claimed by the yEnc headers:
            0  no article carried one yet,
            >0 every article so far agreed on this value,
            -1 articles DISAGREE -> the field is noise (obfuscated posts put a
               different number in every article) and must be ignored."""
        if yenc_size > 0:
            cur = handle[4]
            if cur == 0:
                handle[4] = yenc_size
            elif cur != yenc_size:
                handle[4] = -1
        if end > handle[5]:
            handle[5] = end
        handle[3] += 1
        return handle[3]

    @staticmethod
    def _final_size(handle: List, nzb_file) -> int:
        """Where the file really ends.

        The bytes received are the only thing that cannot lie: when every
        article of the file arrived, the file ends at the highest byte written.
        The yEnc header size is used ONLY to restore the true length of a file
        whose last article(s) never arrived, and only when it is credible:
        every received article agreed on it, it is not smaller than the data,
        and not larger than what the NZB announced. The result is never
        smaller than the highest byte written."""
        high = handle[5]
        claimed = handle[4]
        try:
            total = len(nzb_file.segments)
            listed = int(nzb_file.size)
        except Exception:
            return high
        if handle[3] >= total:
            return high
        if claimed > 0 and high <= claimed <= max(listed, high):
            return claimed
        return high

    def _advance_watermark(self, handle: List, pos: int, end: int) -> int:
        """Fold the just-written range [pos, end) into the file's contiguous
        prefix (bytes final from offset 0). Call with the file lock held.

        handle[6] = watermark, handle[7] = {start: end} of ranges written ahead
        of it, handle[8] = last value announced. O(1) amortised per segment.
        Returns the watermark when it has advanced by at least
        ``progress_granularity`` since the last announcement, else -1.
        """
        water = handle[6]
        if pos > water:
            ahead = handle[7]
            if not ahead:
                ahead = handle[7] = {}
            if end > ahead.get(pos, 0):
                ahead[pos] = end
            return -1
        if end <= water:
            return -1                      # duplicate / already covered
        water = end
        ahead = handle[7]
        if ahead:
            nxt = ahead.pop(water, None)
            while nxt is not None:
                water = nxt
                nxt = ahead.pop(water, None)
        handle[6] = water
        if water - handle[8] >= self.progress_granularity:
            handle[8] = water
            return water
        return -1

    def _advance_file_progress(self, file_idx: int) -> None:
        """Count one processed segment for ``file_idx`` and have the file
        finalized the moment all its segments are accounted for.

        Finalizing closes the file — with the RAM spool that WAITS until its
        last chunk is on disk — then renames it and runs the completion hooks.
        It used to run right here, on the writer thread, under the lock every
        writer takes for every article: one file being closed stopped all
        writing, so the RAM buffer could never absorb anything (writers idle a
        quarter of the time). The lock now
        only covers the count, and the file goes to the finalizer threads."""
        done = None
        with self._progress_lock:
            progress = self._file_progress.get(file_idx)
            if progress is None:
                return
            progress[0] += 1
            if progress[0] >= progress[1]:
                del self._file_progress[file_idx]
                done = self._file_info.get(file_idx)
        if done is None:
            return
        if self._finalizers:
            self._finalize_q.put(done)
        else:                                   # no download running (direct use, tests)
            self._finalize_and_forget(done)

    def _finalize_and_forget(self, nzb_file) -> None:
        try:
            self._finalize_file(nzb_file)
        except Exception as e:
            self._file_issue(nzb_file.index, "finalization failed")
            with self._lock:
                self._stats.errors += 1
            logger.error(f"[FINALIZE] {getattr(nzb_file, 'filename', '?')}: {e}")
        finally:
            with self._progress_lock:
                self._file_info.pop(nzb_file.index, None)

    def _finalizer_worker(self, q: SimpleQueue) -> None:
        """Finalize completed files, in the order they completed. Runs until
        its poison pill: a stop request does not skip files that are complete."""
        while True:
            nzb_file = q.get()
            if nzb_file is None:
                return
            self._finalize_and_forget(nzb_file)

    def _progress_reporter(self, done) -> None:
        """Report progress periodically with smoothed speed."""
        # No initial wait: the first half second of data used to be reported in
        # one lump, which every reader of these figures (the speed graph, the
        # flow trace) showed as a peak above the real rate at the start.

        gc_counter = 0

        # --- Diagnostic telemetry: one CSV row/sec to dler_telemetry_<pid>.csv ---
        telem_writer = None
        telem_file = None
        if self._telemetry:
            import csv as _csv
            telem_path = f"dler_telemetry_{os.getpid()}.csv"
            try:
                telem_file = open(telem_path, "w", newline="", encoding="utf-8")
                telem_writer = _csv.writer(telem_file)
                telem_writer.writerow([
                    "t_s", "speed_mbps", "depth", "conns", "max_conns",
                    "raw_q", "raw_max", "write_q", "write_max",
                    "dl_segs_s", "dec_segs_s", "wr_segs_s", "errors", "put_block_pct",
                ])
                logger.info(f"[TELEM] writing {os.path.abspath(telem_path)}")
            except Exception as e:
                logger.warning(f"[TELEM] could not open telemetry file: {e}")
                telem_writer = None
        telem_t0 = time.time()
        telem_next = telem_t0 + 1.0
        telem_prev_dl = telem_prev_dec = telem_prev_wr = telem_prev_put = 0
        telem_prev_t = telem_t0

        while self._running_event.is_set() and not done.wait(0.1):

            # (No periodic gc.collect() here: segment buffers are plain bytes,
            # freed by refcount the moment the writer drops them — there are no
            # cycles to collect — and on the free-threaded build a collection
            # stops every thread of the process.)

            with self._lock:
                dl_bytes = self._stats.bytes_downloaded
                dl_segs = self._stats.segments_downloaded
                dec_segs = self._stats.segments_decoded
                wr_segs = self._stats.segments_written
                errors = self._stats.errors
                total = self._stats.segments_total

            # Use smoothed speed calculation
            self._speed_tracker.update(dl_bytes)
            speed = self._speed_tracker.speed_mbps

            percent = (wr_segs / total * 100) if total > 0 else 0

            # Show queue depths
            raw_q = self._raw_queue.qsize()
            write_q = self._write_queue.qsize()

            # Visual indicator of queue health (queues are 4000/2000)
            if raw_q > 3600:
                q_status = "FULL"
            elif raw_q > 2400:
                q_status = "HIGH"
            elif raw_q < 400:
                q_status = "LOW"
            else:
                q_status = "OK"

            # Get RAM usage
            ram_mb = get_process_memory_mb()

            pipe_info = ""
            if self._adaptive_pipeline:
                pipe_depth = self._adaptive_pipeline.depth
                with self._workers_lock:
                    nconn = len(self._workers)
                pipe_info = f" | P:{pipe_depth} C:{nconn}/{self._max_conns}"

            print(f"\r[{percent:5.1f}%] {speed:7.1f} MB/s | "
                  f"DL:{dl_segs} -> Dec:{dec_segs} -> Wr:{wr_segs}/{total} | "
                  f"Q[{raw_q}/{write_q}]{pipe_info} | RAM:{ram_mb:.0f}MB | Err:{errors}   ",
                  end="", flush=True)

            # --- Telemetry row (rate-limited to ~1/s) ---
            if telem_writer is not None:
                now = time.time()
                if now >= telem_next:
                    telem_next = now + 1.0
                    dt = now - telem_prev_t
                    put_ns = int(self.backpressure_seconds() * 1e9)
                    with self._workers_lock:
                        nconn = len(self._workers)
                    depth = (self._adaptive_pipeline.depth
                             if self._adaptive_pipeline else self.pipeline_depth)
                    if dt > 0:
                        dl_rate = (dl_segs - telem_prev_dl) / dt
                        dec_rate = (dec_segs - telem_prev_dec) / dt
                        wr_rate = (wr_segs - telem_prev_wr) / dt
                        # % of a worker-second spent blocked on raw_queue.put (downstream backpressure)
                        put_pct = ((put_ns - telem_prev_put) / 1e9) / (dt * max(1, nconn)) * 100
                    else:
                        dl_rate = dec_rate = wr_rate = put_pct = 0
                    try:
                        telem_writer.writerow([
                            f"{now - telem_t0:.1f}", f"{speed:.1f}", depth, nconn, self._max_conns,
                            raw_q, self.raw_queue_size, write_q, self.write_queue_size,
                            f"{dl_rate:.0f}", f"{dec_rate:.0f}", f"{wr_rate:.0f}", errors,
                            f"{put_pct:.1f}",
                        ])
                        telem_file.flush()
                    except Exception:
                        pass
                    telem_prev_dl, telem_prev_dec, telem_prev_wr, telem_prev_put, telem_prev_t = \
                        dl_segs, dec_segs, wr_segs, put_ns, now

            if self.on_progress:
                self.on_progress(self._stats)

        if telem_file is not None:
            try:
                telem_file.close()
            except Exception:
                pass

    def _parse_nzb(self, nzb_path: Path) -> List[NZBFile]:
        """Parse NZB file."""
        files = []
        try:
            overview = scan_nzb(nzb_path, keep_segments=True, indices=self._parse_indices)
            return self._files_from_overview(overview)
        except Exception as e:
            logger.error(f"Failed to parse NZB: {e}")
            return []

    @staticmethod
    def _files_from_overview(overview):
        files = []
        for item in overview.files:
            if not item.segments:
                continue  # another shard or an empty NZB entry
            idx = item.index
            subject = item.subject
            # Extract filename from subject
            filename = subject
            obfuscated = False

            if '"' in subject:
                parts = subject.split('"')
                if len(parts) >= 2 and parts[1].strip():
                    filename = parts[1]
                else:
                    # Quotes but empty/invalid filename = obfuscated
                    obfuscated = True
            else:
                # No quotes in subject - try to extract filename
                # First, strip common part number patterns: (1/0), (01/10), [1/5], etc.
                cleaned = re.sub(r'\s*[\(\[]\d+/\d+[\)\]]\s*$', '', subject).strip()
                if cleaned:
                    # Unquoted "set.r00 yEnc (1/12)" must match first_files.
                    filename = item.filename if cleaned.lower().endswith(" yenc") and "." in item.filename else cleaned

                # Check if remaining looks like random string (no extension)
                if '.' not in filename or (len(filename) > 20 and ' ' not in filename):
                    # Might be obfuscated, but still use what we have
                    if ' ' not in subject and '.' not in subject and len(subject) > 10:
                        obfuscated = True

            item.segments.sort(key=lambda s: s.number)
            files.append(NZBFile(idx, filename, item.total_bytes, item.segments, obfuscated))
        return files

    def _prepare_file(self, nzb_file: NZBFile) -> None:
        """Prepare output file for writing (disk)."""
        try:
            # Handle empty filename
            if not nzb_file.filename or not nzb_file.filename.strip():
                safe_name = f"file_{nzb_file.index:04d}"
                logger.warning(f"[PREPARE] Empty filename for file {nzb_file.index}, using: {safe_name}")
            else:
                safe_name = "".join(c if c.isalnum() or c in '.-_' else '_'
                                   for c in nzb_file.filename)

            # Ensure safe_name is not empty after sanitization
            if not safe_name or not safe_name.strip():
                safe_name = f"file_{nzb_file.index:04d}"
                logger.warning(f"[PREPARE] Sanitized filename empty for file {nzb_file.index}, using: {safe_name}")

            # === HANDLE DUPLICATE FILENAMES ===
            # If this filename was already used, add index suffix
            original_safe_name = safe_name
            if safe_name in self._used_filenames:
                # Find unique name by adding index suffix
                base_name = safe_name
                ext = ""
                # Try to preserve extension
                if '.' in safe_name:
                    last_dot = safe_name.rfind('.')
                    base_name = safe_name[:last_dot]
                    ext = safe_name[last_dot:]

                counter = 1
                while safe_name in self._used_filenames:
                    safe_name = f"{base_name}_{nzb_file.index:03d}{ext}"
                    counter += 1
                    if counter > 1000:  # Safety limit
                        safe_name = f"file_{nzb_file.index:04d}{ext}"
                        break

                logger.info(f"[PREPARE] Duplicate filename '{original_safe_name}' -> using '{safe_name}' for file {nzb_file.index}")

            # Mark this filename as used
            self._used_filenames.add(safe_name)

            filepath = self.output_dir / safe_name
            logger.debug(f"[PREPARE] Creating file: {filepath}")

            # Delete existing file if present (from previous run, not current session)
            if filepath.exists():
                try:
                    filepath.unlink()
                    logger.debug(f"[PREPARE] Deleted existing file: {filepath}")
                except Exception as del_e:
                    # File locked - add unique suffix
                    base_name = safe_name
                    ext = ""
                    if '.' in safe_name:
                        last_dot = safe_name.rfind('.')
                        base_name = safe_name[:last_dot]
                        ext = safe_name[last_dot:]
                    safe_name = f"{base_name}_{nzb_file.index:03d}_new{ext}"
                    filepath = self.output_dir / safe_name
                    self._used_filenames.add(safe_name)
                    logger.warning(f"[PREPARE] Could not delete existing file, using: {safe_name}")

            if self.hide_incomplete:
                # Download under a temporary name; _finalize_file gives the file
                # its real name once it is complete (see PART_SUFFIX).
                filepath = self.output_dir / (safe_name + PART_SUFFIX)
                try:
                    filepath.unlink(missing_ok=True)
                except Exception:
                    pass

            # Handle zero-size files
            if nzb_file.size <= 0:
                logger.warning(f"[PREPARE] File {nzb_file.index} has size {nzb_file.size}, creating empty placeholder")
                # Create empty file but still add to handles so writer doesn't error
                with open(filepath, 'wb') as f:
                    pass
                self._file_paths[nzb_file.index] = filepath
                # Create dummy handle entry so writer can find it (no-op writes)
                self._file_handles[nzb_file.index] = [None, None, 0, 0, 0, 0, 0, None, 0]
                self._file_locks[nzb_file.index] = threading.Lock()
                return

            if self._spool is not None:
                # RAM spool: the file is created with its extent reserved (no
                # tail byte, so NTFS never zero-fills it) and written once, in
                # order, by the spool's disk thread.
                self._spool.open(nzb_file.index, filepath, nzb_file.size)
                self._file_paths[nzb_file.index] = filepath
                self._file_handles[nzb_file.index] = [_SPOOLED, None, nzb_file.size, 0, 0, 0, 0, None, 0]
                self._file_locks[nzb_file.index] = threading.Lock()
                return

            # Create sparse file with correct size
            with open(filepath, 'wb') as f:
                f.seek(nzb_file.size - 1)
                f.write(b'\x00')
            logger.debug(f"[PREPARE] Created sparse file: {filepath} ({nzb_file.size} bytes)")

            # Track file path for potential renaming (obfuscated files)
            self._file_paths[nzb_file.index] = filepath

            if self.write_through:
                # WriteThrough mode: bypass OS cache (DyMaxIO compatible)
                # Use Python file handle with unbuffered writes
                f = open(filepath, 'r+b', buffering=0)  # Unbuffered
                # Store: [file_handle, None (no mmap), allocated size, write_count,
                #         real size from the yEnc header (0 = unknown), high-water mark]
                self._file_handles[nzb_file.index] = [f, None, nzb_file.size, 0, 0, 0, 0, None, 0]
                logger.debug(f"[PREPARE] WriteThrough handle created for file {nzb_file.index}")
            else:
                # mmap mode: fast but uses more RAM
                flags = os.O_RDWR | getattr(os, 'O_BINARY', 0)
                fd = os.open(str(filepath), flags)

                mm = mmap.mmap(fd, nzb_file.size, access=mmap.ACCESS_WRITE)

                # Store: [fd, mmap, allocated size, write_count,
                #         real size from the yEnc header (0 = unknown), high-water mark]
                self._file_handles[nzb_file.index] = [fd, mm, nzb_file.size, 0, 0, 0, 0, None, 0]
                logger.debug(f"[PREPARE] mmap handle created for file {nzb_file.index}")

            self._file_locks[nzb_file.index] = threading.Lock()

        except Exception as e:
            logger.error(f"[PREPARE] EXCEPTION for file {nzb_file.index} '{nzb_file.filename}': {e}")
            import traceback
            logger.error(f"[PREPARE] Traceback: {traceback.format_exc()}")

    # ------------------------------------------------------------------
    # flux-tendu streaming extraction (Plan 1, Task 6) — first-bytes hook
    # ------------------------------------------------------------------
    _FIRST_BYTES_THRESHOLD = 64 * 1024  # fire once this many contiguous head bytes exist

    def _track_first_bytes(self, file_idx: int, pos: int, data_len: int) -> None:
        """Track the contiguous prefix from offset 0 for ``file_idx``.

        Segments arrive out of order, so we coalesce written [pos, pos+len)
        ranges and advance a contiguous high-water mark from 0. When the mark
        reaches the 64 KB threshold we fire ``on_first_bytes`` exactly once.
        Cheap and fully guarded — only runs when ``on_first_bytes`` is set and
        the file has not yet fired. Never raises into the writer hot path.
        """
        try:
            with self._first_bytes_lock:
                if file_idx in self._first_bytes_fired:
                    return
                prefix = self._first_bytes_prefix.get(file_idx, 0)
                pending = self._first_bytes_pending.setdefault(file_idx, {})
                end = pos + data_len
                # Record/extend this range (keep the farthest end for a start pos).
                if end > pending.get(pos, 0):
                    pending[pos] = end
                # Advance the contiguous prefix as far as the pending ranges allow.
                advanced = True
                while advanced:
                    advanced = False
                    for spos in list(pending.keys()):
                        if spos <= prefix < pending[spos]:
                            prefix = pending.pop(spos)
                            advanced = True
                        elif pending[spos] <= prefix:
                            # Fully covered already — drop it.
                            del pending[spos]
                self._first_bytes_prefix[file_idx] = prefix
                if prefix < self._FIRST_BYTES_THRESHOLD:
                    return
                # Threshold reached: mark fired and clean up tracking state.
                self._first_bytes_fired.add(file_idx)
                self._first_bytes_pending.pop(file_idx, None)
                self._first_bytes_prefix.pop(file_idx, None)
        except Exception as e:
            logger.debug(f"[FIRST_BYTES] tracking error file {file_idx}: {e}")
            return

        # Read the head bytes outside the lock and fire the callback.
        self._fire_first_bytes(file_idx)

    def _fire_first_bytes(self, file_idx: int) -> None:
        """Read the first 64 KB of ``file_idx`` from disk and fire the hook."""
        cb = self.on_first_bytes
        if cb is None:
            return
        try:
            with self._file_handles_lock:
                handle = self._file_handles.get(file_idx)
            head = b""
            if handle is not None:
                mm = handle[1]
                if mm is not None:
                    head = bytes(mm[:self._FIRST_BYTES_THRESHOLD])
                elif handle[0] is _SPOOLED and self._spool is not None:
                    try:                         # still in RAM: nothing on disk yet
                        head = self._spool.peek(file_idx, self._FIRST_BYTES_THRESHOLD)
                    except KeyError:
                        head = b""
            if not head:
                # write_through mode (or no mmap): read from disk.
                with self._file_paths_lock:
                    fpath = self._file_paths.get(file_idx)
                if fpath and fpath.exists():
                    with open(fpath, "rb") as fh:
                        head = fh.read(self._FIRST_BYTES_THRESHOLD)
            if not head:
                return
            nzb_file = self._file_info.get(file_idx)
            filename = nzb_file.filename if nzb_file else ""
            cb(filename, head)
        except Exception as e:
            logger.debug(f"[FIRST_BYTES] fire error file {file_idx}: {e}")

    @staticmethod
    def _rename_with_retry(old_path: Path, new_path: Path, attempts: int = 30) -> None:
        """Rename a just-closed file, riding out the brief window in which a
        virus scanner / indexer may still hold it (sharing violation)."""
        for attempt in range(attempts):
            try:
                old_path.rename(new_path)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.05)

    def _file_issue(self, index: int, reason: str) -> None:
        with self._finalize_lock:
            if index in self._file_issues:
                return
            self._file_issues[index] = reason
        if self.on_file_issue is not None:
            try:
                self.on_file_issue(index, reason)
            except Exception:
                logger.exception("Could not report damaged file %d", index)

    def _finalize_file(self, nzb_file: NZBFile) -> None:
        """Close file handles, flush, and rename if obfuscated."""
        file_idx = nzb_file.index

        # Idempotency / race guard (see __init__): the writer path and the
        # shutdown cleanup loop can both call this for the same file. Skip the
        # second call so the handle del / stats / tag hook never double-fire.
        with self._finalize_lock:
            if file_idx in self._finalized_files:
                return
            self._finalized_files.add(file_idx)

        expected = len(nzb_file.segments)
        handle = self._file_handles.get(file_idx)
        written = handle[3] if handle is not None and len(handle) >= 4 else 0
        if written != expected or not handle:
            self._file_issue(file_idx, "segment count mismatch")

        # flux-tendu best-effort: if the 64 KB prefix never became contiguous
        # before completion (small file / odd segment order), fire on_first_bytes
        # now while the file handle is still open, so the Router can still probe.
        if self.on_first_bytes is not None and file_idx not in self._file_issues:
            with self._first_bytes_lock:
                already = file_idx in self._first_bytes_fired
                if not already:
                    self._first_bytes_fired.add(file_idx)
                    self._first_bytes_pending.pop(file_idx, None)
                    self._first_bytes_prefix.pop(file_idx, None)
            if not already:
                self._fire_first_bytes(file_idx)

        with self._file_handles_lock:
            handle = self._file_handles.pop(file_idx, None)
        if handle is not None:
            with self._file_locks.get(file_idx) or self._file_handles_lock:
                try:
                    # The file was allocated from the NZB's per-article sizes,
                    # which are usually the ENCODED sizes (~3% too big). Trim it
                    # to its real length (see _final_size: the highest byte
                    # written; the yEnc header size is believed only in one
                    # narrow case). Without this every such file kept a tail
                    # of zeros.
                    if len(handle) < 9:                 # tolerate legacy short handles
                        handle.extend([0] * (9 - len(handle)))
                    allocated = handle[2]
                    real_size = self._final_size(handle, nzb_file)
                    trim = 0 < real_size < allocated
                    if handle[0] is _SPOOLED:
                        # Blocks until every chunk is on disk and the file is
                        # closed and trimmed to its real size.
                        trim = False
                        spool = self._spool
                        if spool is None:
                            raise OSError("RAM spool is closed")
                        report: Dict[str, object] = {}
                        try:
                            spool.close(file_idx, real_size, report=report)
                        except Exception as e:
                            with self._lock:
                                self._stats.errors += 1
                            self._file_issue(file_idx, "spool close failed")
                            logger.error(f"[FINALIZE] file {file_idx} not fully written: {e}")
                        else:
                            # Self-check: every article of this file was written,
                            # yet the spool has a range it never received. That is
                            # a fault of the writer, not of the post: count it, so
                            # the download is not reported clean and PAR2 runs.
                            if (not report.get("complete", True)
                                    and handle[3] >= len(nzb_file.segments)):
                                with self._lock:
                                    self._stats.errors += 1
                                self._file_issue(file_idx, "unfilled byte range")
                                logger.error(
                                    f"[FINALIZE] INTERNAL: file {file_idx} ({nzb_file.filename}) "
                                    f"has {report.get('incomplete_chunks')} unfilled chunk(s) although "
                                    f"all {len(nzb_file.segments)} articles were written")
                    elif self.write_through:
                        f = handle[0]
                        if f is not None:
                            f.flush()
                            if trim:
                                f.truncate(real_size)
                            f.close()
                    else:
                        fd, mm = handle[0], handle[1]
                        if mm:
                            mm.flush()
                            mm.close()
                        if fd is not None:
                            if trim:
                                os.ftruncate(fd, real_size)
                            os.close(fd)
                    if trim:
                        logger.debug(f"[FINALIZE] file {file_idx}: trimmed "
                                     f"{allocated} -> {real_size} bytes")
                except Exception as e:
                    with self._lock:
                        self._stats.errors += 1
                    self._file_issue(file_idx, "file close failed")
                    logger.error(f"Error closing file handle: {e}")

        # === RENAME OBFUSCATED FILE TO REAL NAME ===
        with self._file_paths_lock:
            _fp_has_path = file_idx in self._file_paths
            old_path = self._file_paths.get(file_idx)
        # Read _renamed_files under _rename_lock — other writer threads insert into
        # it under the same lock (see ~1245); a lock-free read here would race a
        # dict insert/resize under no-GIL (torn read / KeyError).
        with self._rename_lock:
            _has_yenc_name = file_idx in self._renamed_files
            yenc_name = self._renamed_files.get(file_idx)
        # With hide_incomplete the file was downloaded under "<name>.dlerpart";
        # the decision below is made on the name it would have had without it,
        # and the file takes that visible name now if no better one applies.
        _hidden = bool(_fp_has_path and old_path is not None
                       and old_path.name.endswith(PART_SUFFIX))
        _visible_name = (old_path.name[:-len(PART_SUFFIX)] if _hidden
                         else (old_path.name if old_path is not None else ""))
        _renamed_to_real = False
        if _has_yenc_name and _fp_has_path:
            current_name = _visible_name

            # Determine which name is "real" (has proper extension, not random string)
            def looks_like_real_filename(name: str) -> bool:
                """Check if filename looks real (has known extension)."""
                if not name:
                    return False
                # Known archive/media extensions = real filename
                extensions = {'.rar', '.r00', '.r01', '.r02', '.zip', '.7z', '.par2',
                             '.nfo', '.sfv', '.mkv', '.avi', '.mp4', '.iso', '.nzb',
                             '.txt', '.exe', '.msi', '.part1.rar', '.part2.rar', '.part3.rar'}
                name_lower = name.lower()

                # Check known extensions first
                for ext in extensions:
                    if name_lower.endswith(ext):
                        return True

                # Check .rXX pattern (split RAR)
                if re.search(r'\.[r]\d{2}$', name_lower):
                    return True

                # Check .partXX.rar pattern
                if re.search(r'\.part\d+\.rar$', name_lower):
                    return True

                # No known extension = probably obfuscated
                return False

            current_is_real = looks_like_real_filename(current_name)
            yenc_is_real = looks_like_real_filename(yenc_name)

            logger.debug(f"Rename check: current='{current_name}' (real={current_is_real}), yenc='{yenc_name}' (real={yenc_is_real})")

            # Only rename if current name is obfuscated AND yEnc name is real
            if not current_is_real and yenc_is_real:
                # Clean the real filename
                safe_name = "".join(c if c.isalnum() or c in '.-_() ' else '_'
                                   for c in yenc_name)

                # Rename file on filesystem
                new_path = self.output_dir / safe_name
                try:
                    # Handle duplicate names
                    if new_path.exists() and new_path != old_path:
                        base = new_path.stem
                        ext = new_path.suffix
                        counter = 1
                        while new_path.exists():
                            new_path = self.output_dir / f"{base}_{counter}{ext}"
                            counter += 1

                    if old_path.exists():
                        self._rename_with_retry(old_path, new_path)
                        with self._file_paths_lock:
                            self._file_paths[file_idx] = new_path
                        _renamed_to_real = True
                        logger.info(f"Renamed: {old_path.name} -> {new_path.name}")
                except Exception as e:
                    self._file_issue(file_idx, "rename failed")
                    logger.warning(f"Failed to rename {old_path.name}: {e}")

        # hide_incomplete: the file is complete (or as complete as it will get) —
        # give it its visible name. Only now can anything else find it.
        if _hidden and not _renamed_to_real:
            try:
                new_path = self.output_dir / _visible_name
                if new_path.exists():
                    base, ext = new_path.stem, new_path.suffix
                    counter = 1
                    while new_path.exists():
                        new_path = self.output_dir / f"{base}_{counter}{ext}"
                        counter += 1
                if old_path.exists():
                    self._rename_with_retry(old_path, new_path)
                    with self._file_paths_lock:
                        self._file_paths[file_idx] = new_path
            except Exception as e:
                self._file_issue(file_idx, "rename failed")
                with self._lock:
                    self._stats.errors += 1
                logger.error(f"Failed to give {old_path.name} its final name: {e}")

        with self._lock:
            self._stats.files_completed += 1

        issue = self._file_issues.get(file_idx, "")
        if self.on_file_closed is not None:
            try:
                self.on_file_closed(file_idx, self._file_paths.get(file_idx), written, expected, issue)
            except Exception:
                logger.exception("Could not report file closure %d", file_idx)
        if issue:
            return  # keep the scratch path for repair, never feed it to a reader

        # === MP DEMUX TAG-AFTER-RENAME HOOK (Plan 2, Task 5) ===
        # Fires exactly once per file, AFTER the file is closed AND renamed.
        # The path passed is the final on-disk path (post-rename if a rename occurred).
        # A tagging failure must never abort the download.
        if self.on_volume_tagged is not None:
            try:
                with self._file_paths_lock:
                    _tagged_path = self._file_paths.get(file_idx)
                if _tagged_path is not None:
                    self.on_volume_tagged(file_idx, _tagged_path)
            except Exception:
                pass  # tagging failure must never break the download

        # === STREAMING POST-PROCESSING CALLBACK ===
        # Notify listeners that a file is complete (for early PAR2 verification)
        if self.on_file_complete:
            try:
                with self._file_paths_lock:
                    file_path = self._file_paths.get(file_idx)
                if file_path and file_path.exists():
                    self.on_file_complete(file_path, nzb_file.filename)
            except Exception as e:
                logger.debug(f"on_file_complete callback error: {e}")

        # === INCREMENTAL VERIFICATION ===
        # Queue completed file for verification if enabled
        # Note: Check _verify_queue is not None to prevent race conditions during cleanup
        if self._verification_enabled and self._par2_db is not None and self._verify_queue is not None:
            try:
                with self._file_paths_lock:
                    file_path = self._file_paths.get(file_idx)
                if file_path:
                    filename_lower = nzb_file.filename.lower()
                    is_par2 = filename_lower.endswith('.par2')

                    if is_par2:
                        # Register PAR2 file in database
                        if file_path.exists():
                            try:
                                self._par2_db.register_par2_file(file_path)
                                logger.debug(f"[VERIFY] Registered PAR2: {file_path.name}")
                            except Exception as e:
                                logger.warning(f"[VERIFY] Failed to register PAR2 {file_path.name}: {e}")
                    else:
                        # Queue non-PAR2 file for verification
                        if file_path.exists():
                            # Look up PAR2 entry for this file
                            par2_entry = self._par2_db.get_entry_by_filename(
                                file_path.name,
                                actual_filename=nzb_file.filename
                            )
                            self._verify_queue.queue_file_for_verification(
                                file_path=file_path,
                                par2_entry=par2_entry,
                                original_filename=nzb_file.filename
                            )
                            pending = self._verify_queue.get_pending_count()
                            completed = self._verify_queue.get_completed_count()
                            logger.debug(f"[VERIFY] Queued: {file_path.name} (pending={pending}, completed={completed})")
            except Exception as e:
                logger.warning(f"[VERIFY] Error queueing {nzb_file.filename}: {e}")

    def _on_verification_result(self, result: 'FileVerificationResult') -> None:
        """Callback for verification results."""
        if result.status == FileVerificationStatus.VERIFIED:
            logger.info(f"[VERIFY] OK: {result.filename}")
        elif result.status == FileVerificationStatus.DAMAGED:
            logger.warning(f"[VERIFY] DAMAGED: {result.filename} (expected={result.md5_expected}, got={result.md5_computed})")
        elif result.status == FileVerificationStatus.ERROR:
            logger.error(f"[VERIFY] ERROR: {result.filename} - {result.error}")
        else:
            logger.debug(f"[VERIFY] {result.status.name}: {result.filename}")

    def close(self) -> None:
        """Clean up."""
        self._running_event.clear()
        for conn in self._connections:
            conn.close()
        self._connections.clear()


# Entry point for testing
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="DLER Turbo V2 - Separated Pipeline")
    parser.add_argument("nzb", help="NZB file to download")
    parser.add_argument("-c", "--connections", type=int, default=50, help="Download connections")
    parser.add_argument("-d", "--decoders", type=int, default=0, help="Decoder threads (0=auto)")
    parser.add_argument("-w", "--writers", type=int, default=4, help="Writer threads")
    parser.add_argument("-o", "--output", default="downloads", help="Output directory")
    args = parser.parse_args()

    # Load config
    config_path = Path(__file__).parent.parent.parent / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        server = config.get('server', {})
    else:
        print("No config.json found!")
        sys.exit(1)

    server_config = ServerConfig(
        host=server['host'],
        port=server.get('port', 563),
        username=server.get('username', ''),
        password=server.get('password', ''),
        connections=args.connections
    )

    engine = TurboEngineV2(
        server_config=server_config,
        output_dir=Path(args.output),
        download_threads=args.connections,
        decoder_threads=args.decoders,
        writer_threads=args.writers
    )

    try:
        success = engine.download_nzb(Path(args.nzb))
        sys.exit(0 if success else 1)
    finally:
        engine.close()
