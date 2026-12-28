"""
DLER TKinter Application
========================

High-end professional interface using TKinterModernThemes.
Fixed-size frames, adaptive units, elegant design.
"""

from __future__ import annotations

import threading
import time
import logging
from pathlib import Path
from typing import Optional, Callable, Tuple
from dataclasses import dataclass

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# The interface draws itself (gui/window.py) and themes its own ttk widgets
# (gui/ttk_theme.py): the TKinterModernThemes library is no longer used.
HAS_TKMT = False

from .settings_dialog import SettingsDialog

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from .system_tray import SystemTrayManager, set_autostart, is_autostart_enabled
    HAS_SYSTEM_TRAY = True
except ImportError:
    HAS_SYSTEM_TRAY = False
    SystemTrayManager = None

# Drag and drop support (tkinterdnd2 - works at Tcl/Tk level, no Windows hook conflicts)
HAS_DND = False
DND_FILES = None
try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    HAS_DND = True
except ImportError:
    TkinterDnD = None

# Adaptive Extractor for intelligent NZB classification
HAS_ADAPTIVE_EXTRACTOR = False
try:
    from ..core.adaptive_extractor import ReleaseClassifier, ExtractionStrategy, ReleaseType
    HAS_ADAPTIVE_EXTRACTOR = True
except ImportError as e:
    logging.getLogger(__name__).debug(f"Adaptive extractor not available: {e}")

import os

logger = logging.getLogger(__name__)

def format_size(bytes_val: int, show_zero: bool = True) -> str:
    """Format bytes with adaptive units (fixed width output)."""
    if bytes_val == 0:
        return "0.00 MB" if show_zero else "---"
    elif bytes_val < 1024:
        return f"{bytes_val} B"
    elif bytes_val < 1024 * 1024:
        return f"{bytes_val / 1024:.1f} KB"
    elif bytes_val < 1024 * 1024 * 1024:
        return f"{bytes_val / (1024 * 1024):.2f} MB"
    elif bytes_val < 1024 * 1024 * 1024 * 1024:
        return f"{bytes_val / (1024 * 1024 * 1024):.2f} GB"
    else:
        return f"{bytes_val / (1024 * 1024 * 1024 * 1024):.2f} TB"


def format_speed(mbps: float) -> tuple[str, str]:
    """Format speed with adaptive units. Returns (value, unit)."""
    if mbps < 0.001:
        return "0.0", "KB/s"
    elif mbps < 1.0:
        return f"{mbps * 1024:.1f}", "KB/s"
    elif mbps < 1000.0:
        return f"{mbps:.1f}", "MB/s"
    else:
        return f"{mbps / 1024:.2f}", "GB/s"


# --------------------------------------------------------------------------- #
# flux-tendu MP DrainController splice — pure helpers (unit-tested)
#
# These two functions hold the only non-trivial logic of the MP drain splice in
# tkinter_app's _download_thread. They are pulled OUT of the closure (which
# needs a real NNTP download to run) so they can be unit-tested in isolation
# against the real DrainController — exactly the pattern test_router_splice.py
# uses for the single-process Router splice.
# --------------------------------------------------------------------------- #

def drain_completed_to_indices(completed_snapshot) -> tuple[set, dict]:
    """Map the mp_engine ``completed`` channel snapshot to the DrainController's
    ``poll`` inputs.

    The child processes populate a ``multiprocessing.Manager().dict()`` with
    ``{global_nzb_file_index: str(final_on_disk_path)}`` the moment a file is
    written+closed+renamed (the tag invariant). The DrainController wants
    ``(completed_indices: set[int], index_to_path: dict[int, Path])``.

    Pure, total, and defensive: any malformed entry (non-int key, empty/None
    path) is skipped silently so a stray channel value can never raise into the
    drain thread.

    Args:
        completed_snapshot: a plain ``dict`` snapshot of the Manager dict
            (caller passes ``dict(completed)`` so we never iterate a live proxy).

    Returns:
        ``(indices, index_to_path)`` — ``indices`` is ``set(index_to_path)``.
    """
    index_to_path: dict = {}
    for raw_idx, raw_path in (completed_snapshot or {}).items():
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if not raw_path:
            continue
        try:
            index_to_path[idx] = Path(raw_path)
        except (TypeError, ValueError):
            continue
    return set(index_to_path), index_to_path


def drain_finalize_decision(drain_result, base_should_skip, base_path):
    """Map a :class:`DrainResult` to the post-download extraction routing,
    preserving the existing decision when the drain did not own the output.

    Mirrors the single-process Router's ``_finalize_decision`` contract
    (test_router_splice.py) but for the MP drain:

      - drain engaged AND ok  -> SKIP the post-download extraction; the inner
        file is already in ``drain_result`` 's extract dir (caller supplies
        it via ``engaged_path``-less return — see below).
      - otherwise              -> the EXISTING decision (StreamingExtractor's
        ``base_should_skip`` / ``base_path``) is returned UNCHANGED, so an MP
        download where the drain disengaged or aborted runs the post-download
        extractor exactly as today (zero regression).

    The drain NEVER deletes a downloaded volume, so on the not-ok path the proven
    UnRAR/7z extractor re-runs from the complete (PAR2-repaired) set.

    Args:
        drain_result: a ``DrainResult`` (``.engaged``, ``.ok``) or ``None``.
        base_should_skip: the existing ``should_skip_extraction`` value computed
            from the StreamingExtractor stats.
        base_path: the existing streaming path (``Path`` or ``None``).

    Returns:
        ``(should_skip_extraction: bool, drain_owned: bool)`` — ``drain_owned``
        is True only when the drain produced the final output (caller then sets
        ``streaming_path = dc.extract_dir``). When False the caller keeps
        ``base_should_skip`` / ``base_path`` verbatim.
    """
    if drain_result is not None and getattr(drain_result, "engaged", False) \
            and getattr(drain_result, "ok", False):
        return True, True
    return base_should_skip, False


@dataclass
class DownloadState:
    """Current download state for UI updates."""
    speed_mbps: float = 0.0
    progress_percent: float = 0.0
    eta_seconds: float = 0.0
    current_file: str = ""
    downloaded_bytes: int = 0
    total_bytes: int = 0
    segments_done: int = 0
    segments_total: int = 0
    nzb_segments_total: int = 0  # Parsed from NZB, never overwritten
    connections_active: int = 0
    connections_total: int = 0
    queue_raw: int = 0
    queue_write: int = 0
    is_downloading: bool = False
    is_post_processing: bool = False
    status_message: str = "Ready"


class _WidgetShim:
    """Stands in for a widget of the former interface that the orchestration
    still configures (``.config(state=...)``, ``.update_speed(...)``): every
    call is accepted and ignored."""

    def __getattr__(self, name):
        return lambda *a, **k: None

    def __bool__(self):
        return True


class DLERApp:
    """DLER NZB Downloader - High-end professional interface."""

    def __init__(self, start_minimized: bool = False):
        self._state = DownloadState()
        self._turbo_engine = None
        self._config = None
        self._download_queue: list[Path] = []
        self._update_job = None
        self._logo_image = None
        self._icon_image = None
        self._is_paused = False
        self._download_complete = False  # Prevents progress updates after completion
        self._speed_graph = None  # Speed graph widget
        self._system_tray: Optional[SystemTrayManager] = None  # System tray manager
        self._start_minimized = start_minimized  # Start minimized to tray
        self._watch_folder = None
        self._last_pp_result = None
        self._stop_requested = False        # user pressed STOP — abort all stages
        self._mp_stop_event = None          # multiprocessing Event to stop MP child procs
        self._mp_pause_event = None         # multiprocessing Event: set = workers paused
        self._active_processor = None       # currently-running PostProcessor (for STOP)
        self._work_thread = None            # thread of the release in progress (download + post-processing)
        # Precise timing for the recap card (monotonic seconds).
        self._dl_start_ts = 0.0          # download kickoff
        self._dl_last_inc_ts = 0.0       # wall-clock of the last progress-byte increase
        self._dl_last_bytes = 0
        self._final_kind = ""            # relocation / fluxtendu (extraction comes from pp)
        self._final_bytes = 0
        self._final_s = 0.0
        self._drain_engaged_ts = 0.0     # when the flux-tendu drain first engaged

        self._setup_ui()
        self._load_config()
        self._work_job = None  # No automatic sweep of the configured directory.
        self._start_watch_folder()
        self._start_ingest_api()
        self._setup_system_tray()
        # Setup drag-and-drop AFTER system tray (they conflict - windnd vs pystray)
        self._setup_drag_and_drop()

    def _setup_ui(self) -> None:
        """Setup the high-end interface with fixed dimensions."""
        from . import winchrome
        winchrome.declare_dpi_aware()            # before the first window: sharp at 125 % / 150 %
        self._root = tk.Tk()
        from .. import __version__
        self._root.title(f"DLER v{__version__}")
        self._master = self._root
        # Display scaling of Windows: every measure of the interface goes through it.
        self._ui_scale = winchrome.ui_scale(self._master)
        k = self._ui_scale
        self._master.geometry(f"{round(760 * k)}x{round(860 * k)}")
        self._master.minsize(round(760 * k), round(640 * k))
        self._master.resizable(False, True)

        # Set window icon (taskbar icon)
        self._set_window_icon()

        # Handle window close button (X)
        self._master.protocol("WM_DELETE_WINDOW", self._on_window_close)

        # The window is drawn by gui/window.py from a model (gui/feed.py);
        # the former ttk panels (_create_*) are no longer built.
        self._build_view()

        # Start UI update loop
        self._schedule_update()

    # ------------------------------------------------------------------
    # Interface: model -> scene -> window
    # ------------------------------------------------------------------
    def _build_view(self) -> None:
        """Create the window and everything the orchestration still refers to."""
        from .feed import ReleaseFeed
        from .history import HistoryStore
        from .window import Window

        self._feed = ReleaseFeed()
        self._history = HistoryStore(getattr(self, "_history_path", None)
                                     or Path.home() / ".dler" / "history.json")
        self._panel = ""                 # "" | "journal" | "history"
        self._card_id = ""               # history entry opened by the user
        self._last_entry_id = ""         # release that just ended (its card stays until the next add)
        self._journal_last = ("", "", "info")
        self._batch_pos = 0
        self._last_view_refresh = 0.0
        self._last_theme_check = 0.0
        self._last_disk_check = 0.0
        self._disk_cache = {}
        from .nzb_info import SizeCache
        self._nzb_sizes = SizeCache()        # sizes of the queued NZBs, worked out off this thread

        # The orchestration still sets these; nothing displays them any more.
        m_ = self._master
        self._speed_var = tk.StringVar(master=m_, value="0.0")
        self._speed_unit_var = tk.StringVar(master=m_, value="MB/s")
        self._progress_var = tk.DoubleVar(master=m_, value=0.0)
        self._percent_var = tk.StringVar(master=m_, value="  0.0%")
        self._file_var = tk.StringVar(master=m_, value="")
        self._eta_var = tk.StringVar(master=m_, value="")
        self._size_var = tk.StringVar(master=m_, value="")
        self._segments_var = tk.StringVar(master=m_, value="")
        self._conn_var = tk.StringVar(master=m_, value="")
        self._queues_var = tk.StringVar(master=m_, value="")
        self._queue_info_var = tk.StringVar(master=m_, value="Ready")
        self._total_var = tk.StringVar(master=m_, value="")
        self._pause_btn = _WidgetShim()
        self._stop_btn = _WidgetShim()
        self._add_btn = _WidgetShim()
        self._settings_btn = _WidgetShim()
        self._speed_graph = _WidgetShim()
        self._queue_listbox = None

        self._view = Window(self._master, self._build_view_state, self._on_view_action,
                            scale=getattr(self, "_ui_scale", 1.0))
        self._nzb_sizes._on_ready = lambda: self._master.after(0, self._view.refresh)
        self._view.refresh()

    def _apply_ui_settings(self) -> None:
        """Theme and language from the configuration (safe to call any time)."""
        view = getattr(self, "_view", None)
        if view is None:
            return
        try:
            from . import theme as _theme, i18n as _i18n
            ui = self._config.ui if self._config else None
            setting = _theme.theme_setting(ui) if ui is not None else "dark"
            resolved = _theme.resolve_theme(setting, _theme.windows_prefers_dark())
            view.set_theme(resolved)
            if getattr(self, "_titlebar_mode", "") != resolved:
                from . import winchrome            # the title bar follows the theme
                if winchrome.dark_titlebar(self._master, resolved == "dark"):
                    self._titlebar_mode = resolved
            lang = _i18n.resolve_language(getattr(ui, "language", "auto"), _i18n.system_language())
            if lang != view.tr.lang:
                view.set_language(lang)
            tray = getattr(self, "_system_tray", None)
            if tray is not None and getattr(self, "_tray_lang", "") != view.tr.lang:
                self._tray_lang = view.tr.lang      # the tray menu speaks the same language
                tray.set_labels(view.tr.t("tray.show"), view.tr.t("tray.pause"),
                                view.tr.t("tray.resume"), view.tr.t("tray.quit"))
        except Exception as e:
            logger.debug(f"[VIEW] settings not applied: {e}")

    def _free_space(self, path) -> int:
        """Free bytes on the disk of ``path`` (-1 unknown), cached 5 s."""
        import shutil, time as _t
        key = str(path or "")
        if not key:
            return -1
        hit = self._disk_cache.get(key)
        now = _t.monotonic()
        if hit and now - hit[0] < 5.0:
            return hit[1]
        try:
            free = int(shutil.disk_usage(key).free)
        except Exception:
            free = -1
        self._disk_cache[key] = (now, free)
        return free

    def _ready_rows(self) -> list:
        from .scene import ReadyRow
        cfg, tr = self._config, self._view.tr
        rows = []
        if cfg is None:
            return rows
        if cfg.server.host:
            rows.append(ReadyRow("ui.ready.server", True,
                                 tr.t("ui.ready.server_ok", n=tr.count(cfg.server.connections))))
        else:
            rows.append(ReadyRow("ui.ready.server", False, tr.t("ui.ready.server_missing")))
        for key, path in (("ui.ready.scratch", cfg.download.work_dir),
                          ("ui.ready.dest", cfg.postprocess.extract_dir)):
            free = self._free_space(path) if path and Path(path).is_dir() else -1
            if free >= 0:
                rows.append(ReadyRow(key, True, tr.t("ui.ready.path_free", path=str(path), size=tr.size(free))))
            else:
                rows.append(ReadyRow(key, False, tr.t("ui.ready.path_missing", path=str(path or "—"))))
        return rows

    def _shown_entry(self):
        """The history entry whose card is on screen, if any."""
        wanted = self._card_id or (self._last_entry_id if not self._feed.active else "")
        if not wanted:
            return None
        return next((e for e in self._history.entries() if e.id == wanted), None)

    def _build_view_state(self):
        """Everything the window shows right now (called by the window)."""
        import datetime as _dt
        from . import model as _m, theme as _theme
        from .scene import ViewState
        cfg, feed = self._config, self._feed
        entries = self._history.entries()
        vs = ViewState()
        vs.recents = entries[:60] if self._panel == "history" else entries[:8]
        vs.unseen_failures = [e for e in entries if e.outcome == "failed" and not e.seen]
        today = _dt.date.today().isoformat()
        vs.done_today = sum(1 for e in entries
                            if e.ended_at.startswith(today) and e.outcome in ("done", "repaired"))
        vs.queue = [(p.stem, self._nzb_sizes.get(p)) for p in list(self._download_queue)]
        if cfg is not None:
            vs.watch_active = bool(getattr(cfg.watchfolder, "enabled", False))
            vs.watch_folder = str(getattr(cfg.watchfolder, "folder", "") or "")
            vs.theme_setting = _theme.theme_setting(cfg.ui)
        vs.panel = self._panel
        vs.journal_last = self._journal_last
        running = feed.active
        snap = feed.snapshot() if running else None
        card = next((e for e in entries if e.id == self._card_id), None) if self._card_id else None
        last = None
        if not running and not self._download_queue and self._last_entry_id:
            last = next((e for e in entries if e.id == self._last_entry_id), None)
        if card is not None:
            vs.screen, vs.ended, vs.running = "ended", card, running
        elif running and snap is not None:
            vs.screen, vs.release = "running", snap
            vs.chart_recv, vs.chart_dest = feed.chart()
            vs.paused = bool(snap.paused)
            vs.can_pause = snap.receive.status == _m.ACTIVE and self._turbo_engine is not None
            vs.can_stop = not self._stop_requested
            vs.dest_rate_hint = getattr(self, "_dest_rate_hint", None)
        elif last is not None:
            vs.screen, vs.ended = "ended", last
        else:
            vs.screen, vs.ready = "idle", self._ready_rows()
        return vs

    def _sync_feed(self) -> None:
        """Carry the reception figures the orchestration keeps into the model."""
        feed = self._feed
        if not feed.active:
            return
        import time as _t
        st, cfg, eng = self._state, self._config, self._turbo_engine
        agg = getattr(self, "_mp_last_agg", None) or {}
        mib = 1024 * 1024
        if agg:
            missing = agg.get("missing", 0)
            ram_used, ram_budget = agg.get("spool_ram_mb", 0) * mib, agg.get("spool_budget_mb", 0) * mib
            conns = agg.get("connections", st.connections_active)
        else:
            missing = getattr(getattr(eng, "_stats", None), "missing", 0) if eng is not None else 0
            ram_used, ram_budget = eng.spool_usage() if eng is not None and hasattr(eng, "spool_usage") else (0, 0)
            conns = st.connections_active
        feed.set_total(st.total_bytes, st.nzb_segments_total or st.segments_total,
                       final_estimate=getattr(self, "_payload_estimate", 0))
        feed.receive(self._dl_last_bytes, articles_done=st.segments_done, connections=conns,
                     connections_max=(cfg.server.connections if cfg else st.connections_total),
                     raw_queue=st.queue_raw, write_queue=st.queue_write, missing=missing,
                     ram_used=ram_used, ram_budget=ram_budget)
        feed.paused(bool(getattr(self, "_is_paused", False)))
        now = _t.monotonic()
        if cfg is not None and now - self._last_disk_check >= 5.0:
            self._last_disk_check = now
            feed.disks(self._free_space(cfg.download.work_dir), self._free_space(cfg.postprocess.extract_dir))

    def _finish_release(self, outcome: str, failure=None, files: int = 0, dest: str = "",
                        size: int = 0, message: str = "") -> None:
        """Record the end of the current release (once) and remember its card."""
        try:
            entry = self._feed.finish(outcome, failure=failure, files_count=files, dest_path=dest,
                                      size_bytes=size, message=message)
            if entry is None:
                return
            self._history.add(entry)
            self._last_entry_id = entry.id
        except Exception as e:
            logger.debug(f"[VIEW] release not recorded: {e}")

    def _on_view_action(self, action: str) -> None:
        """A control of the window was activated."""
        entry = self._shown_entry()
        if action in ("add", "drop"):
            self._add_nzb()
        elif action == "pause":
            self._toggle_pause()
        elif action == "stop":
            self._stop_download()
        elif action.startswith("settings"):
            self._show_settings()
        elif action.startswith("theme."):
            name = action.split(".", 1)[1]
            if self._config is not None and name in ("light", "dark", "auto"):
                self._config.ui.theme = name
                self._config.ui.dark_mode = name != "light"      # older builds only know this one
                try:
                    from ..utils.config import save_config
                    save_config(self._config)
                except Exception as e:
                    logger.warning(f"[VIEW] theme not saved: {e}")
                self._apply_ui_settings()
        elif action == "journal":
            self._panel = "" if self._panel else "journal"
        elif action == "see_journal":
            self._panel = "journal"
        elif action == "history":
            self._panel = "history"
        elif action == "back_running":
            self._card_id = ""
        elif action.startswith("recent."):
            self._card_id, self._panel = action.split(".", 1)[1], ""
            opened = next((e for e in self._history.entries() if e.id == self._card_id), None)
            if opened is not None and opened.outcome == "failed" and not opened.seen:
                self._history.update(opened.id, seen=True)
        elif entry is None:
            return
        elif action == "open_dest":
            self._open_folder(entry.dest_path)
        elif action == "open_scratch":
            self._open_folder(entry.kept_dir)
        elif action in ("dismiss", "retry"):
            from ..core.failed_keep import discard_kept
            nzb = Path(entry.nzb_path) if entry.nzb_path else None
            if action == "retry" and (nzb is None or not nzb.exists()):
                self._say("log.retry_missing", "warning", path=entry.nzb_path)
                return
            if entry.kept_dir:
                from ..core.workspace import WorkArea
                try:
                    with WorkArea(self._config.download.work_dir) as workspace:
                        if not discard_kept(entry.kept_dir, workspace):
                            self._say("log.kept_protected", "warning")
                except (OSError, ValueError):
                    self._say("log.kept_protected", "warning")
                    return
            self._history.update(entry.id, seen=True, kept_dir="", kept_bytes=0)
            self._card_id = self._last_entry_id = ""
            if action == "retry":
                self._download_queue.append(nzb)
                self._say("log.queued_again", "info", name=nzb.name)
                if not self._state.is_downloading:
                    self._start_next_download()

    def _open_folder(self, path: str) -> None:
        try:
            if path and Path(path).exists():
                os.startfile(str(path))
            else:
                self._say("log.folder_missing", "warning", path=path)
        except Exception as e:
            self._say("log.cannot_open", "warning", path=path, error=e)

    def _setup_drag_and_drop(self) -> None:
        """Setup drag-and-drop for NZB files using tkinterdnd2.

        tkinterdnd2 works at the Tcl/Tk level (not Windows message hooks),
        so it's compatible with pystray system tray.

        We use Tcl commands directly to work with any existing Tk window
        (including TKinterModernThemes).

        NOTE: We use Tcl callbacks instead of Python bind() to avoid
        the "expected integer but got %#" TclError bug in tkinter.
        See: https://github.com/python/cpython/issues/94861
        """
        if not HAS_DND:
            logger.debug("Drag-and-drop not available (tkinterdnd2 not installed)")
            return

        try:
            # Load TkDND extension into existing Tk interpreter
            TkinterDnD._require(self._master)

            # Register window as drop target using Tcl commands directly
            self._master.tk.call('tkdnd::drop_target', 'register', self._master, DND_FILES)

            # Create a Tcl command that calls our Python handler
            # This avoids the tkinter event substitution bug
            def drop_handler(data):
                self._on_drop_files(data)
                return 'copy'  # Return the action

            # Register the Python function as a Tcl command
            drop_cmd = self._master.register(drop_handler)

            # Bind to TkDND drop events using Tcl eval
            # TkDND generates <<Drop:TYPE>> events for specific types
            # The %D substitution contains dropped file paths
            # We wrap %D in braces to pass it as a single argument (paths may contain spaces)
            for event in ('<<Drop>>', '<<Drop:DND_Files>>'):
                self._master.tk.eval(f'bind {self._master} {event} {{{drop_cmd} {{%D}}}}')

            logger.info("Drag-and-drop enabled for NZB files (tkinterdnd2)")
        except Exception as e:
            logger.warning(f"Could not setup drag-and-drop: {e}")

    def _on_drop_files(self, raw_data: str) -> None:
        """Handle dropped files (NZB files). Called via Tcl callback with file paths.

        tkdnd passes file paths as a string. Paths with spaces are enclosed
        in curly braces: {path with spaces}
        """
        logger.info(f"[DND] Raw drop data: {repr(raw_data)}")

        # Parse file paths from tkdnd format
        # tkdnd on Windows can return paths in various formats:
        # - Simple path: C:/path/to/file.nzb
        # - Path with spaces in braces: {C:/path with spaces/file.nzb}
        # - Multiple paths space-separated
        files = []

        # Strip outer whitespace
        raw_data = raw_data.strip()

        # Handle double braces from Tcl binding + tkdnd: {{path}} -> {path}
        while raw_data.startswith('{{') and raw_data.endswith('}}'):
            raw_data = raw_data[1:-1]
            logger.debug(f"[DND] Unwrapped double braces: {repr(raw_data)}")

        if '{' in raw_data:
            # Handle curly brace notation for paths with spaces
            import re
            brace_paths = re.findall(r'\{([^}]+)\}', raw_data)
            remaining = re.sub(r'\{[^}]+\}', '', raw_data).strip()
            files.extend(brace_paths)
            if remaining:
                files.extend(remaining.split())
        else:
            # No braces - could be single path or space-separated paths
            # Check if it looks like a single Windows path (contains drive letter)
            if len(raw_data) > 2 and raw_data[1] == ':':
                # Windows path - but might have spaces. Check if file exists as single path.
                # Try the whole string first (handles "C:/path with spaces/file.nzb")
                test_path = Path(raw_data.replace('/', '\\') if '/' in raw_data else raw_data)
                if test_path.exists():
                    files = [raw_data]
                else:
                    # Doesn't exist as-is, try splitting on drive letter patterns
                    # This handles multiple Windows paths: "C:/file1.nzb D:/file2.nzb"
                    import re
                    # Split on space followed by drive letter (C:, D:, etc.)
                    parts = re.split(r'\s+(?=[A-Za-z]:)', raw_data)
                    files = [p.strip() for p in parts if p.strip()]
            else:
                files = raw_data.split()

        logger.info(f"[DND] Parsed {len(files)} file(s): {files}")

        # Filter for NZB files only
        nzb_files = []
        for f in files:
            # Normalize path: handle forward slashes from tkdnd on Windows
            f_normalized = f.replace('/', '\\') if '/' in f else f
            path = Path(f_normalized)

            exists = path.exists()
            suffix = path.suffix.lower()
            logger.info(f"[DND] Checking: '{path}' exists={exists} suffix='{suffix}'")

            if exists and suffix == '.nzb':
                nzb_files.append(path)
            elif not exists:
                # Try without normalization in case Path handles it
                path_orig = Path(f)
                if path_orig.exists() and path_orig.suffix.lower() == '.nzb':
                    nzb_files.append(path_orig)
                    logger.info(f"[DND] Found with original path: {path_orig}")

        if not nzb_files:
            self._say("log.no_nzb", "warning")
            logger.warning(f"[DND] No valid NZB found. Raw: {repr(raw_data)}")
            return

        # Add to queue
        for path in nzb_files:
            self._download_queue.append(path)
            self._say("log.queued", "info", name=path.name)
            logger.info(f"Queued (drag-drop): {path.name}")

        self._update_queue_info()

        # Start download if not already running
        if not self._state.is_downloading:
            self._start_next_download()

    def _get_logo_path(self) -> Optional[Path]:
        """Get the path to logo.png."""
        logo_path = Path(__file__).parent.parent.parent / "logo.png"
        return logo_path if logo_path.exists() else None

    def _set_window_icon(self) -> None:
        """Set the window/taskbar icon."""
        if not HAS_PIL:
            return

        try:
            logo_path = self._get_logo_path()
            if logo_path:
                img = Image.open(logo_path)
                # Create icon in multiple sizes for taskbar
                icon_img = ImageTk.PhotoImage(img.resize((32, 32), Image.Resampling.LANCZOS))
                self._icon_image = icon_img  # Keep reference
                self._master.iconphoto(True, icon_img)
        except Exception as e:
            logger.warning(f"Could not set window icon: {e}")

    def _load_logo(self) -> Optional[ImageTk.PhotoImage]:
        """Load logo.png for header display."""
        if not HAS_PIL:
            return None

        try:
            logo_path = self._get_logo_path()
            if logo_path:
                img = Image.open(logo_path)
                # Resize to fit header (40x40)
                img = img.resize((40, 40), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(img)
        except Exception as e:
            logger.warning(f"Could not load logo: {e}")

        return None

    def _load_config(self) -> None:
        """Load configuration."""
        try:
            from ..utils.config import load_config
            self._config = load_config()
            logger.info("Configuration loaded")
        except Exception as e:
            logger.warning(f"Could not load config: {e}")
            self._config = None
        self._apply_ui_settings()

    def _purge_download_temp(self, reason: str = "") -> None:
        """Retry only previously retired jobs under the active lock."""
        from ..core.failed_keep import purge_scratch
        job = getattr(self, "_work_job", None)
        if job is not None:
            removed, freed = purge_scratch(job.workspace)
            if removed:
                logger.info("[CLEAN] removed %d retired jobs (%d bytes)", removed, freed)

    def _keep_failed_release(self, release_name: str):
        from ..core.failed_keep import keep_failed_release
        if self._stop_requested:
            return None, 0
        kept, size = keep_failed_release(getattr(self, "_work_job", None), release_name)
        if kept is not None:
            self._say("log.kept", "warning", path=kept)
        return kept, size

    def _make_room_for(self, needed_bytes: int) -> None:
        """Before a download: if the work disk lacks room for it, drop the
        oldest kept failures (and forget their folder in the history)."""
        try:
            from ..core.failed_keep import make_room
            removed = make_room(self._work_job.workspace, int(needed_bytes * 1.05))
            if not removed:
                return
            gone = {str(Path(p)) for p in removed}
            for e in self._history.entries():
                if e.kept_dir and str(Path(e.kept_dir)) in gone:
                    self._history.update(e.id, kept_dir="", kept_bytes=0)
            logger.info("[KEEP] %d kept failure(s) deleted to make room for the download", len(removed))
            self._say("log.kept_dropped", "warning", count=len(removed))
        except Exception as e:
            logger.debug(f"[KEEP] make room skipped: {e}")

    def _say(self, key: str, level: str = "info", count=None, **kw) -> None:
        """A journal line in the language of the interface (any thread).
        ``count`` picks the singular or plural form of ``key``."""
        try:
            tr = self._view.tr
            text = tr.plural(key, count, **kw) if count is not None else tr.t(key, **kw)
        except Exception:
            text = key
        self._log(text, level)

    def _tr(self, key: str, **kw) -> str:
        try:
            return self._view.tr.t(key, **kw)
        except Exception:
            return key

    def _log(self, message: str, level: str = "info") -> None:
        """Add a line to the journal (any thread)."""
        from datetime import datetime
        stamp = datetime.now().strftime("%H:%M:%S")
        self._journal_last = (stamp, str(message), level)

        def update():
            view = getattr(self, "_view", None)
            if view is not None:
                view.append_log(stamp, str(message), level)

        try:
            self._master.after(0, update)       # Tk calls from the main thread only
        except Exception:
            pass

    def _show_settings(self) -> None:
        """Show settings dialog."""
        SettingsDialog(self._master, self._config, self._on_settings_saved,
                       theme=self._view.theme, lang=self._view.tr.lang, scale=self._view.scale)

    def _on_settings_saved(self, config) -> None:
        """Handle settings save."""
        self._config = config
        self._queue_info_var.set("Settings saved")
        self._apply_ui_settings()
        # A running engine keeps its settings through the current release.
        # Rebuild it on the next one, including when saved mid-transfer.
        self._refresh_engine = True
        if self._turbo_engine and not self._state.is_downloading:
            self._turbo_engine = None
        self._start_watch_folder()
        self._start_ingest_api()

    def _add_nzb(self) -> None:
        """Add NZB files."""
        files = filedialog.askopenfilenames(
            title="Select NZB Files",
            filetypes=[("NZB Files", "*.nzb"), ("All Files", "*.*")]
        )

        if not files:
            return

        for f in files:
            path = Path(f)
            self._download_queue.append(path)
            self._say("log.queued", "info", name=path.name)
            logger.info(f"Queued: {path.name}")

        self._update_queue_info()

        if not self._state.is_downloading:
            self._start_next_download()

    def _update_queue_info(self) -> None:
        """Update queue info."""
        count = len(self._download_queue)
        if count == 0:
            self._queue_info_var.set("Queue empty")
        elif count == 1:
            self._queue_info_var.set("1 file in queue")
        else:
            self._queue_info_var.set(f"{count} files in queue")

    def _start_watch_folder(self) -> None:
        """(Re)start the watchfolder from current config."""
        self._stop_watch_folder()
        wf = getattr(self._config, "watchfolder", None)
        if not wf or not wf.enabled or not wf.folder:
            return
        try:
            from ..core.watch_folder import WatchFolder
            self._watch_folder = WatchFolder(wf.folder, on_nzb=self._on_watch_nzb,
                                             poll_interval_s=wf.poll_interval_s)
            self._watch_folder.start()
        except Exception as e:
            logger.warning(f"[WATCH] could not start: {e}")

    def _stop_watch_folder(self) -> None:
        if self._watch_folder:
            try:
                self._watch_folder.stop()
            except Exception:
                pass
            self._watch_folder = None

    def _on_watch_nzb(self, path) -> None:
        """Called from the watchfolder thread; marshal to the Tk thread."""
        def _add():
            from pathlib import Path as _P
            p = _P(path)
            self._download_queue.append(p)
            self._update_queue_info()
            self._say("log.watch_queued", "info", name=p.name)
            auto = getattr(self._config.watchfolder, "auto_start", True)
            if auto and not self._state.is_downloading:
                self._start_next_download()
        self._master.after_idle(_add)

    def _start_ingest_api(self) -> None:
        """(Re)start the local NZB ingest HTTP API from current config."""
        self._stop_ingest_api()
        ia = getattr(self._config, "ingest_api", None)
        if not ia or not ia.enabled:
            return
        try:
            from pathlib import Path as _P

            from ..core.ingest_api import IngestApiServer
            from ..utils.config import CONFIG_DIR
            spool = _P(CONFIG_DIR) / "ingest_spool"
            self._ingest_api = IngestApiServer(
                host=ia.host, port=ia.port, token=ia.token,
                on_nzb=self._on_watch_nzb, spool_dir=spool,
            )
            self._ingest_api.start()
            self._say("log.api_listening", "info", host=ia.host, port=ia.port)
        except Exception as e:
            logger.warning(f"[INGEST] failed to start: {e}")
            self._ingest_api = None

    def _stop_ingest_api(self) -> None:
        srv = getattr(self, "_ingest_api", None)
        if srv is not None:
            try:
                srv.stop()
            except Exception:
                pass
            self._ingest_api = None

    def _build_script_context(self, release, nzb, output_dir, extract_dir,
                              success, repaired, files_extracted, download_bytes,
                              duration_s=0.0, segments_done=0, segments_total=0,
                              connections=0, num_processes=1,
                              drain_engaged=False, drain_aborted=False,
                              dl_mbps=0.0, dl_s=0.0, final_mbps=0.0, final_s=0.0,
                              final_kind="", final_bytes=0, total_s=0.0,
                              freethreaded=False) -> dict:
        dur = float(duration_s or 0)
        avg = (int(download_bytes or 0) / dur / 1e6) if dur > 0 else 0.0
        return {"release": release, "nzb": str(nzb or ""), "output_dir": str(output_dir or ""),
                "extract_dir": str(extract_dir or ""), "success": bool(success),
                "repaired": bool(repaired), "files_extracted": int(files_extracted or 0),
                "download_bytes": int(download_bytes or 0),
                "duration_s": int(dur), "avg_speed_mbps": round(avg, 1),
                "segments_done": int(segments_done or 0), "segments_total": int(segments_total or 0),
                "connections": int(connections or 0), "num_processes": int(num_processes or 1),
                # flux-tendu MP drain mode — reflects the REAL path taken so the
                # recap card never hardcodes 295/170. drain_engaged True means the
                # inner file was streamed to the destination via the overlapped demux;
                # drain_aborted True means it engaged but aborted (PAR2/CRC) and
                # the existing extractor produced the output instead.
                "drain_engaged": bool(drain_engaged), "drain_aborted": bool(drain_aborted),
                "dl_mbps": float(dl_mbps or 0), "dl_s": float(dl_s or 0),
                "final_mbps": float(final_mbps or 0), "final_s": float(final_s or 0),
                "final_kind": str(final_kind or ""), "final_bytes": int(final_bytes or 0),
                "total_s": float(total_s or 0), "freethreaded": bool(freethreaded)}

    def _relocate_direct_release(self, scratch_dir: Path, final_dir: Path,
                                 reloc_result=None) -> Tuple[Path, bool, bool]:
        """Finish a direct ("no archive") release once its download is over.

        Returns ``(directory holding the release, verified, repaired)`` where
        ``verified`` means the payload is known intact (clean transfer, or PAR2
        repaired it) so post-processing must not run PAR2 again.

        * ``reloc_result.ok``: the overlapped relocation (StreamRelocator)
          already put the payload on the destination during the download and
          released its sources — only scratch leftovers remain to be removed.
        * otherwise the payload is relocated now. If the download was NOT
          proven clean, PAR2 verifies/repairs on the fast scratch disk FIRST
          (it used to run on the slow destination disk, after the copy).
          Recovery files are never copied once the payload is verified.

        Never loses data: a source is only deleted after its copy succeeded.
        """
        import time as _t
        import shutil

        from ..core.workspace import safe_tree, WorkError
        job = getattr(self, "_work_job", None)
        if (job is None or scratch_dir != job.data or not job.owns_data()
                or not safe_tree(scratch_dir)):
            raise WorkError("Refusing to relocate an unowned working directory")
        cfg = getattr(self, "_job_config", None) or self._config

        def _purge_scratch() -> None:
            if not job.owns_data() or not safe_tree(scratch_dir):
                raise WorkError("Working directory changed during relocation")
            for f in list(scratch_dir.iterdir()):
                try:
                    f.unlink() if f.is_file() else shutil.rmtree(f, ignore_errors=True)
                except Exception:
                    pass
            try:
                scratch_dir.rmdir()
            except Exception:
                pass

        # --- overlapped relocation already done ---------------------------------
        if reloc_result is not None and getattr(reloc_result, "ok", False):
            mb = reloc_result.bytes_relocated / 1e6
            secs = max(float(reloc_result.seconds), 0.001)
            logger.info(f"[DIRECT] relocated {mb:.0f} MB from scratch to destination overlapped with the download "
                        f"({secs:.1f}s, {mb / secs:.0f} MB/s)")
            self._final_kind = "relocation"
            self._final_bytes = int(reloc_result.bytes_relocated)
            self._final_s = float(reloc_result.seconds)
            _purge_scratch()              # proven-clean download: recovery files are useless
            return final_dir, True, False

        # --- relocate now ---------------------------------------------------------
        verified = bool(getattr(self, "_dl_clean", False))
        repaired = False
        if not verified and cfg and cfg.postprocess.enabled:
            try:
                from ..core.post_processor import PostProcessor
                pp = PostProcessor(
                    download_dir=scratch_dir, extract_dir=scratch_dir,
                    par2_path=cfg.postprocess.par2_path or None,
                    sevenzip_path=cfg.postprocess.sevenzip_path or None)
                pp.par2_threads = getattr(cfg.postprocess, "par2_threads", 0)
                pp.par2_memory_mb = getattr(cfg.postprocess, "par2_memory_mb", 0)
                par2_files = pp.find_par2_files(scratch_dir)
                if par2_files and pp.par2_path:
                    self._queue_info_var.set("PAR2 verify/repair...")
                    self._say("log.par2_before_move", "info")
                    verified, repaired, msg = pp.verify_par2(par2_files[0])
                    logger.info(f"[DIRECT] PAR2 on scratch: verified={verified} "
                                f"repaired={repaired} ({msg})")
            except Exception as e:
                logger.warning(f"[DIRECT] PAR2 on scratch failed to run: {e}")

        final_dir.mkdir(parents=True, exist_ok=True)
        self._queue_info_var.set("Relocating to destination...")
        t0 = _t.time()
        moved = 0
        for f in sorted(scratch_dir.iterdir()):
            if not f.is_file():
                continue
            if verified and f.suffix.lower() == ".par2":
                try:
                    f.unlink()            # payload verified: never copy recovery files
                except Exception:
                    pass
                continue
            target = final_dir / f.name
            try:
                # Source read overlapped with the unbuffered destination write.
                # Safe: the scratch source is kept until the copy returned.
                from ..core.unbuffered_writer import overlapped_copy
                moved += overlapped_copy(f, target, write_through=False)
                f.unlink()
            except Exception as e:
                logger.warning(f"[DIRECT] unbuffered relocate failed for {f.name}, "
                               f"falling back to copy: {e}")
                shutil.copy2(f, target)
                try:
                    moved += target.stat().st_size
                except Exception:
                    pass
                try:
                    f.unlink()
                except Exception:
                    pass
        dt = max(_t.time() - t0, 0.001)
        logger.info(f"[DIRECT] relocated {moved / 1e6:.0f} MB from scratch to destination in {dt:.1f}s "
                    f"({moved / 1e6 / dt:.0f} MB/s)")
        self._final_kind = "relocation"
        self._final_bytes = int(moved)
        self._final_s = float(dt)
        try:
            scratch_dir.rmdir()
        except Exception:
            pass
        return final_dir, verified, repaired

    def _fire_post_script(self, context: dict) -> None:
        """Queue the post-process hook and return immediately.

        The hook can run for seconds (and up to ``timeout_s`` if it hangs); the
        next queued download must not wait for it. Scripts run one at a time, in
        order, on a single background thread."""
        ps = getattr(self._config, "post_script", None)
        if not ps or not ps.enabled or not ps.command.strip():
            return
        import queue as _queue
        q = getattr(self, "_post_script_queue", None)
        if q is None:
            q = self._post_script_queue = _queue.SimpleQueue()
        q.put((ps.command, dict(context), ps.timeout_s))
        worker = getattr(self, "_post_script_thread", None)
        if worker is None or not worker.is_alive():
            worker = threading.Thread(target=self._post_script_worker,
                                      name="DLER-PostScript", daemon=True)
            self._post_script_thread = worker
            worker.start()

    def _post_script_worker(self) -> None:
        import queue as _queue
        q = self._post_script_queue
        while True:
            try:
                command, context, timeout_s = q.get(timeout=2.0)
            except _queue.Empty:
                return                      # idle: a later hook starts a new worker
            try:
                from ..core.post_script import run_post_script
                self._say("log.script_running", "info")
                ok, msg = run_post_script(command, context, timeout_s=timeout_s)
                self._say("log.script_result", "success" if ok else "warning", message=msg)
            except Exception as e:
                logger.warning(f"[POST-SCRIPT] error: {e}")

    def _start_next_download(self) -> None:
        """Start next download."""
        if not self._download_queue:
            self._state.is_downloading = False
            self._stop_btn.config(state="disabled")
            self._pause_btn.config(state="disabled")
            self._queue_info_var.set("Queue complete")
            self._batch_pos = 0
            return

        if not self._config or not self._config.server.host:
            messagebox.showerror(self._tr("msg.no_server.title"), self._tr("msg.no_server.text"))
            return

        nzb_path = self._download_queue.pop(0)
        self._state.current_file = nzb_path.name
        self._state.is_downloading = True
        self._download_complete = False  # Reset for new download
        self._state.progress_percent = 0  # Reset progress
        self._stop_btn.config(state="normal")
        self._pause_btn.config(state="normal")

        # Reset speed graph + the GUI-side speed smoother for the new download
        if self._speed_graph:
            self._speed_graph.reset()
        self._gui_speed = None

        # New interface: a fresh model for this release
        try:
            from ..core.failure_codes import disk_of
            self._batch_pos += 1
            self._card_id = self._last_entry_id = ""
            self._mp_last_agg = None
            self._payload_estimate = 0
            self._feed.begin(nzb_path.stem, 0, self._batch_pos, self._batch_pos + len(self._download_queue),
                             nzb_path=str(nzb_path),
                             scratch_disk=disk_of(self._config.download.work_dir),
                             dest_disk=disk_of(self._config.postprocess.extract_dir))
            from ..core.ram_spool import queue_caps
            self._feed.queue_caps(*queue_caps(self._config.turbo.raw_queue_size,
                                              self._config.turbo.write_queue_size))
            self._dest_rate_hint = self._history.average_dest_rate(self._config.postprocess.extract_dir)
        except Exception as e:
            logger.debug(f"[VIEW] feed not started: {e}")

        # Log download start
        self._say("log.starting", "info", name=nzb_path.name)

        thread = threading.Thread(target=self._download_thread, args=(nzb_path,), daemon=True)
        self._work_thread = thread          # alive from the first byte to the end of post-processing
        thread.start()

    def _download_thread(self, nzb_path: Path) -> None:
        """Background download."""
        self._stop_requested = False        # fresh download — clear any prior STOP
        from contextlib import ExitStack
        from copy import deepcopy
        from ..core.workspace import check_layout, WorkArea, WorkError
        from ..core.failed_keep import _folder_name
        stack = ExitStack()
        job = None
        published = None
        self._work_job = None
        self._active_processor = None
        streaming_pp = None  # Streaming post-processor for early PAR2
        streaming_extractor = None  # Streaming RAR extractor
        # flux-tendu live splice: StreamingRouter probes header bytes and streams
        # plain stored RAR straight to the destination during download. Constructed
        # below (even for obfuscated NZBs — it probes by bytes, not filenames).
        router = None  # StreamingRouter (flux-tendu streaming extraction)
        router_owns = False  # Sticky: once the Router engages it owns extraction
        # One owner for speculative archive writes in either download mode.
        drain_controller = drain_result = archive_events = drain_completed = None
        archive_ok = True
        direct_to_destination = False  # True if downloading directly to final location
        # Direct fast-path: download to a scratch subfolder (fast), then
        # unbuffered-relocate to the final dir post-download. Both set in the
        # direct setup block below; used by the post-download relocate.
        direct_scratch_dir = None  # scratch subfolder the engine downloads to
        direct_final_dir = None    # target dir files are relocated to
        # Overlapped relocation of direct releases (copy to the destination WHILE downloading).
        reloc_driver = None        # RelocationDriver (thread pumping a StreamRelocator)
        reloc_result = None        # RelocateResult once the download is over
        # Extract-while-downloading through UnRAR for the sets flux-tendu declines
        # (compressed / multi-file / password-protected).
        overlap_unrar = None       # OverlappedUnrar
        unrar_overlap_ok = False   # True once it produced the complete, checksummed output
        direct_par2_repaired = False  # PAR2 repaired the payload on scratch
        release_title = nzb_path.stem
        has_archives = True  # Default to True for safety
        is_obfuscated = False  # Assume not obfuscated unless detected
        extraction_plan = None  # Adaptive extraction plan (set by classifier)

        try:
            self._last_pp_result = None
            self._job_config = cfg = deepcopy(self._config)
            workspace = stack.enter_context(WorkArea(check_layout(cfg)))
            self._work_job = job = workspace.new_job()
            self._purge_download_temp("download-start")
            if self._turbo_engine is None or getattr(self, "_refresh_engine", False):
                self._refresh_engine = False
                self._init_engine()

            if self._turbo_engine is None:
                self._queue_info_var.set("Failed to initialize")
                self._state.is_downloading = False
                return

            # Reset on every job, even if the NNTP engine is being reused.
            self._turbo_engine.output_dir = job.data

            # === NZB ANALYSIS: Get metadata before download ===
            from ..core.nzb_parser import scan_nzb
            use_mp = bool(cfg.turbo.use_multiprocess)
            parse_start = time.time()
            overview = scan_nzb(nzb_path, keep_segments=not use_mp)
            parse_end = time.time()
            logger.info("[NZB] parsed %d files in %.3fs", len(overview.files), parse_end - parse_start)
            if self._stop_requested:
                return
            metadata = None
            nzb_password = None  # Password from NZB metadata

            # Extract password from NZB ALWAYS (needed for RAM mode even if disk post-processing disabled)
            try:
                from ..core.post_processor import PostProcessor
                metadata = PostProcessor.parse_nzb_metadata(nzb_path, overview)
                if metadata.password:
                    nzb_password = metadata.password
                    logger.info("[NZB] Archive password found")
            except Exception as e:
                logger.warning(f"[NZB] Could not extract password: {e}")

            if (cfg and
                cfg.postprocess.enabled and
                cfg.postprocess.extract_dir):
                try:
                    from ..core.post_processor import quick_nzb_analysis

                    release_title, has_archives, is_obfuscated = quick_nzb_analysis(nzb_path, overview)

                    release_title = _folder_name(release_title)

                    # === ADAPTIVE CLASSIFICATION: Analyze NZB before download ===
                    extraction_plan = None
                    if HAS_ADAPTIVE_EXTRACTOR and has_archives:
                        try:
                            classifier = ReleaseClassifier()
                            classification = classifier.classify(overview.get_main_files())

                            extraction_plan = ExtractionStrategy.create_plan(classification)

                            logger.info(f"[ADAPTIVE] Release type: {classification.release_type.value} "
                                       f"(confidence: {classification.confidence:.0%})")
                            logger.info(f"[ADAPTIVE] Plan: {len(extraction_plan.stages)} stages, "
                                       f"expects_nested={extraction_plan.expects_nested}")

                            # Override obfuscated detection with classification result
                            if classification.is_obfuscated:
                                is_obfuscated = True
                                logger.info("[ADAPTIVE] Confirmed obfuscated NZB")

                        except Exception as e:
                            logger.warning(f"[ADAPTIVE] Classification failed: {e}, will use reactive extraction")
                            extraction_plan = None

                    if not has_archives:
                        # Download to scratch so destination writes can overlap reception.
                        final_dir = Path(cfg.postprocess.extract_dir) / release_title
                        direct_final_dir = final_dir

                        direct_scratch_dir = job.data
                        direct_scratch_dir.mkdir(parents=True, exist_ok=True)

                        self._turbo_engine.output_dir = direct_scratch_dir
                        direct_to_destination = True
                        logger.info(
                            f"DIRECT-TO-DESTINATION: No archives detected, downloading to "
                            f"scratch {direct_scratch_dir} (destination {direct_final_dir})"
                        )
                    else:
                        # Has archives → use temp dir (normal flow)
                        self._turbo_engine.output_dir = job.data
                        logger.info(f"NORMAL FLOW: Archives detected, downloading to temp dir")

                except Exception as e:
                    logger.warning(f"NZB analysis failed: {e}, using normal flow")
                    self._turbo_engine.output_dir = job.data

            # Get actual download dir after potential override
            download_dir = self._turbo_engine.output_dir
            from ..core.overlapped_unrar import names_allow_overlap, rar_volume_plan
            from ..core.overlapped_7z import volume_plan, download_first
            from ..core.ram_rar import rar_volume_index_from_filename
            _nzb_names = list(getattr(metadata, "filenames", None) or [])
            if len(_nzb_names) != len(overview.files):
                _nzb_names = []  # missing names would shift global indices
            rar_order = rar_volume_plan(_nzb_names) if names_allow_overlap(_nzb_names) else {}
            vols7 = volume_plan(_nzb_names)
            first_files = ([_nzb_names[i] for i in sorted(rar_order, key=rar_order.get)]
                           if rar_order else download_first(vols7 or []))
            named_rar = any(rar_volume_index_from_filename(name) is not None
                            for name in (_nzb_names or [f.filename for f in overview.files]))
            can_extract = bool(cfg.postprocess.enabled and cfg.postprocess.extract_dir
                               and cfg.postprocess.auto_extract and has_archives
                               and not direct_to_destination)
            # Do not assume NZB order for ambiguous, gapped or multiple RAR sets.
            use_archive_events = can_extract and (
                bool(first_files) or ((use_mp or is_obfuscated) and not named_rar))
            legacy_streaming = can_extract and not (use_mp or use_archive_events or named_rar)
            self._turbo_engine.on_file_complete = None
            self._turbo_engine.on_file_issue = self._turbo_engine.on_file_closed = None


            # === STREAMING PAR2: Setup early verification ===
            if (not use_mp and not use_archive_events and cfg.postprocess.enabled and
                getattr(cfg.postprocess, 'streaming_par2', False)):
                try:
                    from ..core.post_processor import StreamingPostProcessor

                    streaming_pp = StreamingPostProcessor(
                        download_dir=download_dir,
                        par2_path=getattr(cfg.postprocess, 'par2_path', None),
                        on_early_issue=lambda msg: self._queue_info_var.set(f"PAR2: {msg[:25]}..."),
                        on_progress=lambda msg, _: logger.debug(f"Streaming PAR2: {msg}")
                    )
                    logger.info("Streaming PAR2 enabled - will verify during download")

                except Exception as e:
                    logger.warning(f"Streaming PAR2 setup failed: {e}")
                    streaming_pp = None

            # === STREAMING EXTRACTION: Setup RAR extraction during download ===
            # IMPORTANT: Disabled for obfuscated NZBs because we can't reliably detect
            # when all RAR parts are complete (filenames aren't known until download)
            if legacy_streaming and not is_obfuscated:
                try:
                    from ..core.post_processor import StreamingExtractor

                    extract_dir = Path(cfg.postprocess.extract_dir)

                    streaming_extractor = StreamingExtractor(
                        download_dir=download_dir,
                        extract_dir=extract_dir / release_title,
                        sevenzip_path=getattr(cfg.postprocess, 'sevenzip_path', None),
                        password=nzb_password,  # Password from NZB metadata
                        max_parallel=2,  # Conservative during download
                        threads_per_extraction=4,
                        on_extraction_start=lambda name: self._say("log.stream_extract", "info", name=name),
                        on_extraction_complete=lambda name, ok, n: self._say(
                            "log.stream_extracted" if ok else "log.stream_extract_failed",
                            "success" if ok else "error", name=name, n=n
                        )
                    )
                    if nzb_password:
                        logger.info(f"StreamingExtractor configured with NZB password")
                    logger.info("Streaming Extraction enabled - will extract RAR sets during download")

                except Exception as e:
                    logger.warning(f"Streaming Extraction setup failed: {e}")
                    streaming_extractor = None
            elif is_obfuscated and has_archives:
                logger.info("Streaming Extraction DISABLED for obfuscated NZB - using post-download extraction")

            # === FLUX-TENDU STREAMING ROUTER: Setup header-byte streaming ===
            # The Router probes the archive HEADER bytes (not NZB filenames), so
            # unlike StreamingExtractor it works for obfuscated NZBs too — that is
            # the whole point. It streams plain stored RAR4/RAR5 directly to the
            # destination during download, and falls back silently (finalize()
            # returns False) for anything non-streamable. It NEVER deletes the
            # downloaded volumes, so the proven extraction path is always intact.
            #
            # Reset any stale hook from a prior download on the reused engine first
            # (the engine instance persists across downloads).
            try:
                self._turbo_engine.on_first_bytes = None
            except Exception:
                pass

            if legacy_streaming:
                try:
                    from ..core.post_processor import StreamingRouter

                    router_extract_dir = Path(cfg.postprocess.extract_dir) / release_title
                    router = StreamingRouter(
                        extract_dir=router_extract_dir,
                        password=nzb_password,  # Same password StreamingExtractor uses
                    )
                    # Single-process engine fires on_first_bytes; MP degrades via the
                    # lazy probe inside the Router on the first on_file_complete.
                    try:
                        self._turbo_engine.on_first_bytes = router.on_first_bytes
                    except Exception as e:
                        logger.debug(f"[STREAM] could not register on_first_bytes: {e}")
                    logger.info(f"[STREAM] StreamingRouter armed (target: {router_extract_dir})")

                except Exception as e:
                    logger.warning(f"[STREAM] StreamingRouter setup failed: {e}")
                    router = None

            # === COMBINED CALLBACK: Register with engine ===
            def combined_file_complete(file_path: Path, filename: str) -> None:
                """Combined callback for PAR2 streaming, Router, and RAR extraction.

                Ordering is load-bearing:
                  1. Router FIRST — it engages (and starts owning extraction) before
                     anything else sees the volume.
                  2. streaming_pp (PAR2) ALWAYS — verification is independent of
                     extraction, so it runs regardless of who owns extraction.
                  3. streaming_extractor ONLY IF the Router does NOT own this
                     download — never let both write the same destination.

                Sticky ownership: once router.streaming_active flips True it owns
                extraction for the WHOLE download (router_owns latches True), so a
                later volume that arrives after a transient inactive state can never
                re-enable the StreamingExtractor and double-write.
                """
                nonlocal router_owns

                # 1. Router FIRST (fully guarded — a streaming failure must never
                #    raise into the download flow; the Router self-protects too).
                if router is not None:
                    try:
                        router.on_file_complete(file_path, filename)
                    except Exception as e:
                        logger.debug(f"[STREAM] Router callback error: {e}")
                    try:
                        # Latch ownership the moment the Router engages.
                        router_owns = router_owns or router.streaming_active
                    except Exception:
                        pass

                # 2. PAR2 streaming — always (independent of extraction).
                if streaming_pp:
                    try:
                        streaming_pp.on_file_complete(file_path, filename)
                    except Exception as e:
                        logger.debug(f"Streaming PAR2 callback error: {e}")

                # 3. StreamingExtractor — gated: skip once the Router owns this
                #    download so the destination is never written by both.
                if streaming_extractor and not router_owns:
                    try:
                        streaming_extractor.on_file_complete(file_path, filename)
                    except Exception as e:
                        logger.debug(f"Streaming Extractor callback error: {e}")

            # Register the combined callback whenever any streaming feature is
            # active. The Router is always armed when post-processing has archives,
            # so this is effectively always set in the normal flow.
            if streaming_pp or streaming_extractor or router:
                self._turbo_engine.on_file_complete = combined_file_complete

            self._parse_nzb_size(nzb_path, overview)
            self._make_room_for(self._state.total_bytes)

            self._queue_info_var.set(f"Downloading...")
            logger.info(f"Starting: {nzb_path}")

            start_time = time.time()
            self._dl_start_ts = time.monotonic()
            self._dl_last_inc_ts = self._dl_start_ts
            self._dl_last_bytes = 0
            self._final_kind = ""; self._final_bytes = 0; self._final_s = 0.0
            self._drain_engaged_ts = 0.0
            # True once the engine proved the transfer intact (every article
            # present + yEnc CRC checked) -> post-processing may skip PAR2.
            self._dl_clean = False
            # The data is proven intact although articles are missing: they all
            # belong to PAR2 recovery volumes (see TurboEngineV2.payload_clean).
            self._dl_payload_clean = False
            self._prior_par2_repaired = False     # a PAR2 repair made before post-processing (direct releases)
            self._mp_last_agg = None      # last aggregate of the worker stats (RAM spool report)
            if self._stop_requested:
                return
            from ..core.unbuffered_writer import set_download_active, set_spool_pressure

            def _archive_progress():
                if drain_controller is not None and drain_controller.engaged:
                    self._feed.final(done_bytes=drain_controller.bytes_written, kind="extract")
                elif overlap_unrar is None or not overlap_unrar.started:
                    return
                if not self._drain_engaged_ts:
                    self._drain_engaged_ts = time.monotonic()

            if use_archive_events:
                try:
                    from ..core.archive_events import ArchiveEvents
                    from ..core.drain_controller import DrainController
                    from ..core.overlapped_unrar import OverlappedUnrar
                    from ..core.overlapped_7z import Overlapped7z
                    target = Path(cfg.postprocess.extract_dir) / release_title
                    _ou_box = {}
                    def _extract_progress(_n, _name=""):
                        self._feed.final(done_bytes=_n, total_bytes=_ou_box["ou"].unpacked_seen, kind="extract")

                    if vols7:
                        required_names = set(vols7)
                        required = {i for i, name in enumerate(_nzb_names)
                                    if Path(name).name in required_names}
                        _ou_box["ou"] = Overlapped7z(
                            target, PostProcessor._get_bundled_tools_dir() / "7z.dll", vols7,
                            password=nzb_password, on_progress=_extract_progress)
                    else:
                        drain_controller = DrainController(
                            target, password=nzb_password, volume_order=rar_order or None)
                        required = set(rar_order)
                        if rar_order:
                            _ou_box["ou"] = OverlappedUnrar(
                                target, password=nzb_password, expected_names=_nzb_names,
                                on_progress=_extract_progress)
                        else:
                            # Opaque names: ignore known companions and recovery files.
                            from ..core.overlapped_unrar import is_companion
                            required = {f.index for f in overview.files if not is_companion(f.filename)}
                    if _ou_box and _ou_box["ou"].eligible:
                        overlap_unrar = _ou_box["ou"]
                    if drain_controller is not None or overlap_unrar is not None:
                        if use_mp:
                            from ..core.mp_engine import CompletedChannel
                            drain_completed = CompletedChannel(progress=False)
                        archive_events = ArchiveEvents(
                            required, drain_controller, overlap_unrar, channel=drain_completed,
                            should_stop=lambda: self._stop_requested, on_progress=_archive_progress)
                        logger.info("[ARCHIVE] %d required volumes, priority %s", len(required), first_files[:3])
                except Exception:
                    logger.exception("[ARCHIVE] setup failed, using regular extraction")
                    if drain_completed is not None:
                        drain_completed.close()
                    drain_completed = drain_controller = overlap_unrar = archive_events = None

            def _finish_archives(success):
                nonlocal archive_ok, drain_result, unrar_overlap_ok
                if archive_events is None:
                    return
                archive_ok = archive_events.finish(success and not self._stop_requested)
                if not archive_ok:
                    self._dl_clean = self._dl_payload_clean = False
                    self._feed.final_reset()
                if drain_controller is not None:
                    try:
                        drain_result = drain_controller.finish(download_ok=archive_ok)
                        logger.info("[DRAIN] finish ok=%s %s", drain_result.ok, drain_result.reason)
                        if drain_result.ok and self._drain_engaged_ts:
                            self._final_kind = "fluxtendu"
                            self._final_s = max(0.0, time.monotonic() - self._drain_engaged_ts)
                    except Exception:
                        drain_controller.request_abort("finalization failed")
                        logger.exception("[DRAIN] finalization failed")
                if overlap_unrar is not None:
                    try:
                        free = not (drain_controller and drain_controller.engaged)
                        if free and archive_ok and not self._stop_requested:
                            overlap_unrar.start_if_ready()
                            if overlap_unrar.started:
                                self._queue_info_var.set("Extracting...")
                        result = overlap_unrar.finish(
                            download_ok=bool(archive_ok and free and not self._stop_requested),
                            should_stop=lambda: self._stop_requested)
                        unrar_overlap_ok = bool(result.ok and free and archive_ok)
                        logger.info("[ARCHIVE] finish ok=%s %s", result.ok, result.reason)
                        if unrar_overlap_ok:
                            self._final_kind = "fluxtendu"
                            self._final_s = max(0.0, time.monotonic() - overlap_unrar.started_at)
                    except Exception:
                        overlap_unrar.abort()
                        logger.exception("[ARCHIVE] finalization failed")

            if use_mp:
                from ..core.mp_engine import download_multiprocess
                from ..core.turbo_engine_v2 import TurboStatsV2

                def _mp_progress(agg):
                    try:
                        import time as _t
                        _b = int(agg.get("bytes_downloaded", 0) or 0)
                        # Children set their 'clean' slot just before exiting; the
                        # final aggregate after the last child exit carries it.
                        self._dl_clean = bool(agg.get("clean", 0))
                        self._dl_payload_clean = bool(agg.get("payload_clean", 0))
                        if self._mp_last_agg is None:
                            self._feed.queue_caps(agg.get("raw_queue_size", 0), agg.get("write_queue_size", 0))
                            if "processes" in agg:
                                self._say("log.worker_limits", workers=agg["processes"],
                                          floor=agg["min_connections"], cap=mp_server_config.connections,
                                          decode=agg["decoder_threads"], write=agg["writer_threads"])
                        self._mp_last_agg = agg
                        set_spool_pressure(agg.get("spool_pressure_pct", 0))
                        if _b > self._dl_last_bytes:
                            self._dl_last_bytes = _b
                            self._dl_last_inc_ts = _t.monotonic()
                        st = TurboStatsV2()
                        st.bytes_downloaded = agg.get("bytes_downloaded", 0)
                        st.bytes_written = agg.get("bytes_downloaded", 0)
                        st.segments_downloaded = agg.get("segments_downloaded", 0)
                        st.segments_total = agg.get("segments_total", 0)
                        st.segments_written = agg.get("segments_downloaded", 0)
                        st.errors = agg.get("errors", 0)
                        st.start_time = start_time
                        self._on_progress(st)
                        # The main engine is idle in MP mode, so _on_progress read
                        # 0 connections/queues from it. Override with the real
                        # per-child totals the workers report through the shared array.
                        self._state.connections_active = agg.get("connections", 0)
                        self._state.connections_total = getattr(
                            cfg.server, "connections", self._state.connections_active)
                        self._state.queue_raw = agg.get("raw_queue", 0)
                        self._state.queue_write = agg.get("write_queue", 0)
                    except Exception:
                        logger.exception("[MP] could not display worker progress")

                # Release any sockets retained from a previous local transfer.
                mp_server_config = self._turbo_engine.server_config
                mp_output_dir = self._turbo_engine.output_dir
                try:
                    self._turbo_engine.disconnect()
                    logger.info("[MP] Released main-engine connections so child processes own the full budget")
                except Exception as e:
                    logger.debug(f"[MP] main-engine disconnect skipped: {e}")

                # Stop handle so the STOP button can terminate the child processes.
                import multiprocessing as _mp
                self._mp_stop_event = _mp.get_context("spawn").Event()
                # Pause handle: the Pause button sets it, the workers suspend reception.
                self._mp_pause_event = _mp.get_context("spawn").Event()
                self._is_paused = False
                if self._stop_requested:
                    self._mp_stop_event = self._mp_pause_event = None
                    if drain_completed is not None:
                        drain_completed.close()
                    return

                if direct_to_destination and direct_final_dir is not None:
                    try:
                        from ..core.mp_engine import CompletedChannel
                        from ..core.stream_relocate import StreamRelocator, RelocationDriver
                        drain_completed = CompletedChannel()
                        reloc_driver = RelocationDriver(
                            StreamRelocator(direct_final_dir,
                                            on_progress=lambda _n: self._feed.final(done_bytes=_n, kind="move")),
                            channel=drain_completed)
                        reloc_driver.start()
                        logger.info(f"[RELOC] overlapped relocation armed (target: {direct_final_dir})")
                    except Exception as e:
                        logger.warning(f"[RELOC] setup failed -> post-download relocation ({e})")
                        reloc_driver = None
                        drain_completed = None

                if archive_events is not None:
                    archive_events.start()

                # Default so the finally below is safe even if the call raises
                # (the original exception then propagates to the outer handler).
                success = False
                # While the transfer runs, the extraction / relocation writers
                # of THIS process issue small requests so they never starve the
                # scratch disk (same RAID driver); see unbuffered_writer.
                set_download_active(True)
                try:
                    success = download_multiprocess(
                        nzb_path,
                        mp_server_config,
                        mp_output_dir,
                        num_processes=getattr(cfg.turbo, "num_processes", 0),
                        turbo_kwargs={
                            **cfg.turbo.engine_kwargs(),
                            "hide_incomplete": overlap_unrar is not None,
                            "first_files": first_files,
                            **cfg.turbo.spool_kwargs(),
                        },
                        files_meta=[(f.index, f.total_bytes) for f in overview.files if f.segment_count],
                        progress_cb=_mp_progress,
                        stop_event=self._mp_stop_event,
                        completed=drain_completed,
                        pause_event=self._mp_pause_event,
                    )
                finally:
                    # The worker processes are gone: nothing is left to signal,
                    # and a Stop pressed from now on must not touch this event.
                    self._mp_stop_event = None
                    set_download_active(False)      # extraction may use full-size requests now
                    # The download itself ends HERE: what follows (drain / relocation
                    # catch-up) is final-write time, not download time.
                    dl_end_time = time.time()
                    self._feed.receive_done()
                    try:
                        from ..core.mp_engine import spool_report
                        logger.info(f"[MP] download phase {dl_end_time - start_time:.1f}s; "
                                    + spool_report(getattr(self, "_mp_last_agg", None) or {}))
                    except Exception:
                        pass
                    # Stop and join the poll thread, then finalize the drain.
                    _finish_archives(success)
                    if reloc_driver is not None:
                        try:
                            if success and self._dl_clean and not self._stop_requested:
                                self._queue_info_var.set("Relocating to destination...")
                            reloc_result = reloc_driver.finish(
                                clean=bool(success and self._dl_clean and not self._stop_requested),
                                should_stop=lambda: self._stop_requested)
                            logger.info(f"[RELOC] finish -> ok={reloc_result.ok} "
                                        f"reason={reloc_result.reason!r}")
                        except Exception as e:
                            logger.warning(f"[RELOC] finish raised -> post-download relocation ({e})")
                            try:
                                reloc_driver.abort(str(e))
                            except Exception:
                                pass
                            reloc_result = None
                    # Always release the completion channel.
                    if drain_completed is not None and hasattr(drain_completed, "close"):
                        try:
                            drain_completed.close()
                        except Exception:
                            pass

                self._mp_stop_event = None
                self._mp_pause_event = None
            else:
                # Single-process engine: same overlapped relocation, fed by the
                # engine's callbacks directly (no pipe needed).
                _eng = self._turbo_engine
                _eng.first_files = first_files
                _eng.hide_incomplete = overlap_unrar is not None
                if archive_events is not None:
                    archive_events.start()
                    _eng.on_file_issue = archive_events.issue
                    _eng.on_file_closed = archive_events.closed
                _prev_tag_hook = getattr(_eng, "on_volume_tagged", None)
                if direct_to_destination and direct_final_dir is not None:
                    try:
                        from ..core.stream_relocate import StreamRelocator, RelocationDriver
                        _relocator = StreamRelocator(
                            direct_final_dir,
                            on_progress=lambda _n: self._feed.final(done_bytes=_n, kind="move"))
                        reloc_driver = RelocationDriver(_relocator)
                        _eng.on_file_prepared = _relocator.file_prepared
                        _eng.on_file_progress = _relocator.file_progress
                        _eng.on_volume_tagged = _relocator.file_done
                        reloc_driver.start()
                        logger.info(f"[RELOC] overlapped relocation armed (target: {direct_final_dir})")
                    except Exception as e:
                        logger.warning(f"[RELOC] setup failed -> post-download relocation ({e})")
                        reloc_driver = None
                success = False
                set_download_active(True)
                try:
                    success = self._turbo_engine.download_nzb(nzb_path, overview=overview)
                    self._dl_clean = bool(success and _eng.download_clean)
                    self._dl_payload_clean = bool(success and _eng.payload_clean)
                    self._dl_last_bytes = _eng._stats.bytes_downloaded
                    if _eng.t_first_article:
                        logger.info("[FLOW] XML +0..%.3fs, first auth +%.3fs, last auth +%.3fs, "
                                    "first BODY +%.3fs, first article +%.3fs, last article +%.3fs, "
                                    "files closed +%.3fs",
                                    parse_end - parse_start, _eng.t_first_connected - parse_start,
                                    _eng.t_connected - parse_start, _eng.t_first_body - parse_start,
                                    _eng.t_first_article - parse_start, _eng.t_last_article - parse_start,
                                    _eng.t_files_closed - parse_start)
                finally:
                    set_download_active(False)
                    dl_end_time = time.time()
                    self._feed.receive_done()
                    # The engine instance is reused: never leave this download's hooks on it.
                    _eng.on_file_prepared = None
                    _eng.on_file_progress = None
                    _eng.on_volume_tagged = _prev_tag_hook
                    _eng.on_file_issue = _eng.on_file_closed = None
                    _eng.first_files = []
                    _eng.hide_incomplete = False
                    _finish_archives(success)
                    if reloc_driver is not None:
                        try:
                            if success and self._dl_clean and not self._stop_requested:
                                self._queue_info_var.set("Relocating to destination...")
                            reloc_result = reloc_driver.finish(
                                clean=bool(success and self._dl_clean and not self._stop_requested),
                                should_stop=lambda: self._stop_requested)
                            logger.info(f"[RELOC] finish -> ok={reloc_result.ok} "
                                        f"reason={reloc_result.reason!r}")
                        except Exception as e:
                            logger.warning(f"[RELOC] finish raised -> post-download relocation ({e})")
                            try:
                                reloc_driver.abort(str(e))
                            except Exception:
                                pass
                            reloc_result = None
            elapsed = dl_end_time - start_time
            last_article = ((self._mp_last_agg or {}).get("last_article_ms", 0) / 1000
                            if use_mp else _eng.t_last_article)
            if start_time <= last_article <= dl_end_time:
                self._dl_last_inc_ts = self._dl_start_ts + (last_article - start_time)

            # User pressed STOP during the download → do NOT start post-processing
            # (which would otherwise kick off PAR2 repair on the partial download).
            if self._stop_requested:
                logger.info("[STOP] Download aborted by user — skipping post-processing")
                return

            # Mark download as complete BEFORE setting final values
            # This prevents progress callback from overwriting
            self._download_complete = True

            if success:
                # Get final stats from engine.
                # In MP mode the main engine's _stats are EMPTY (the child processes
                # did the downloading); the real totals are already aggregated into
                # self._state by _mp_progress/_on_progress, so don't overwrite them
                # with the main engine's zeros (that produced "0.00 GB ... 0.0 MB/s").
                if self._turbo_engine and not use_mp:
                    final_stats = self._turbo_engine._stats
                    self._state.downloaded_bytes = final_stats.bytes_written
                    self._state.segments_done = final_stats.segments_written
                    if final_stats.segments_total > 0:
                        self._state.segments_total = final_stats.segments_total

                # Force progress to 100% on completion
                self._state.progress_percent = 100.0
                self._state.eta_seconds = 0
                self._state.speed_mbps = 0

                avg_speed = self._state.downloaded_bytes / (elapsed * 1024 * 1024) if elapsed > 0 else 0
                self._queue_info_var.set(f"Complete! {avg_speed:.1f} MB/s avg")

                # Log download completion
                size_gb = self._state.downloaded_bytes / (1024 * 1024 * 1024)
                self._say("log.received", "success", size=self._view.tr.size(self._state.downloaded_bytes),
                          time=self._view.tr.duration(elapsed),
                          rate=self._view.tr.rate(avg_speed * 1024 * 1024))

                # Force immediate UI update on main thread
                self._master.after(0, self._force_100_percent)

                # === DIRECT FAST-PATH RELOCATE: scratch -> final ===
                # For non-archive ("direct-to-destination") releases the media
                # file was downloaded to a fast scratch subfolder. Relocate
                # every file to the final dir using the unbuffered sequential
                # writer (~295 MB/s vs ~120 buffered). Mode-agnostic: runs for
                # BOTH MP and single-process direct downloads (gated only on
                # direct_to_destination). After this, post-processing must use
                # direct_final_dir — the files now live there. NEVER loses
                # data: on any unbuffered failure it falls back to shutil.copy2,
                # so the file always ends up at the destination.
                if direct_to_destination and direct_scratch_dir is not None \
                        and direct_final_dir is not None and direct_scratch_dir.exists():
                    # Overlapped relocation already done during the download, or
                    # relocate now (PAR2 on the scratch disk first if the download
                    # was not proven clean). Post-processing then reads from the destination.
                    download_dir, _direct_verified, _direct_repaired = \
                        self._relocate_direct_release(direct_scratch_dir, direct_final_dir,
                                                      reloc_result)
                    if _direct_verified:
                        self._dl_clean = True      # payload verified: PP must not re-run PAR2
                    direct_par2_repaired = _direct_repaired
                    self._prior_par2_repaired = bool(_direct_repaired)

                # === WAIT FOR STREAMING EXTRACTIONS ===
                streaming_extracted_files = 0
                remaining_archives = []

                if streaming_extractor:
                    self._say("log.stream_wait", "info")
                    self._queue_info_var.set("Finishing extractions...")

                    # Wait for pending extractions (max 5 minutes)
                    streaming_extractor.wait_for_pending(timeout=300)

                    # Get results
                    completed = streaming_extractor.get_completed_extractions()
                    streaming_extracted_files = streaming_extractor.get_total_extracted_files()
                    remaining_archives = streaming_extractor.get_remaining_archives()

                    if completed:
                        success_count = sum(1 for _, ok, _ in completed if ok)
                        logger.info(f"Streaming extraction: {success_count}/{len(completed)} sets extracted, {streaming_extracted_files} files")
                        if success_count > 0:
                            self._say("log.stream_done", "success", files=streaming_extracted_files, archives=success_count)

                    if remaining_archives:
                        logger.info(f"Remaining archives for post-processing: {len(remaining_archives)}")

                    # Shutdown extractor
                    streaming_extractor.shutdown()

                # === POST-PROCESSING (PAR2 + Extraction) ===
                logger.info(f"Download complete, checking post-processing...")
                logger.info(f"Config exists: {cfg is not None}")
                if cfg:
                    logger.info(f"Postprocess enabled: {cfg.postprocess.enabled}")

                if cfg and cfg.postprocess.enabled:
                    # === POST-PROCESSING ===
                    # Get early PAR2 result from streaming verification if available
                    early_par2_result = None
                    if streaming_pp:
                        # Wait briefly for early PAR2 to finish if it's running
                        streaming_pp.wait_for_par2(timeout=5)
                        early_par2_result = streaming_pp.get_early_result()
                        if early_par2_result:
                            verified, _, msg = early_par2_result
                            logger.info(f"Early PAR2 result available: verified={verified}, {msg}")
                            if not verified:
                                self._say("log.par2_needed", "warning")

                    # Determine if we should skip extraction (streaming handled it)
                    should_skip_extraction = (streaming_extracted_files > 0 and not remaining_archives)
                    # Path the streaming layer wrote to (StreamingExtractor by default).
                    streaming_path = (
                        Path(cfg.postprocess.extract_dir) / release_title
                        if should_skip_extraction else None
                    )

                    # === FLUX-TENDU ROUTER FINALIZE ===
                    # If the Router engaged and produced the full CRC-verified
                    # output, the inner file(s) are ALREADY in the destination — skip
                    # the normal extraction. finalize() returns False on any
                    # non-streamable/abort case, in which case we fall through to the
                    # existing logic UNCHANGED (the Router never deleted the
                    # downloaded RAR volumes, so the proven UnRAR/7z path re-extracts
                    # correctly). Fully guarded: a Router error can never break PP.
                    if router is not None:
                        router_ok = False
                        try:
                            router_ok = router.finalize()
                        except Exception as e:
                            logger.warning(f"[STREAM] Router finalize raised -> fallback ({e})")
                            router_ok = False

                        if router_ok:
                            should_skip_extraction = True
                            streaming_path = router.extract_dir
                            self._say("log.direct_written", "success")
                            logger.info(
                                f"[STREAM] Router finalized OK -> skipping extraction "
                                f"(files already in {router.extract_dir})"
                            )
                        elif router_owns:
                            # Router engaged then aborted mid-stream: it already
                            # deleted its partial outputs. The downloaded RAR volumes
                            # are still on disk, so run the FULL post-download
                            # extraction (do not skip) from the proven path.
                            should_skip_extraction = False
                            streaming_path = None
                            self._say("log.direct_aborted", "warning")
                            logger.info(
                                "[STREAM] Router engaged then aborted -> full re-extraction "
                                "from downloaded volumes"
                            )

                    # === FLUX-TENDU MP DRAIN FINALIZE ===
                    # MP-only. If the DrainController engaged AND finished ok, the
                    # inner file is already at the destination (CRC-verified) -> skip extraction.
                    # ANY other outcome (disengaged / aborted / not-ok / drain
                    # disabled) leaves should_skip_extraction / streaming_path at
                    # the value the StreamingExtractor logic above computed, so the
                    # existing MP post-download extraction runs EXACTLY as today.
                    # Fully guarded — a drain error can never break PP.
                    if drain_controller is not None:
                        try:
                            new_skip, drain_owned = drain_finalize_decision(
                                drain_result, should_skip_extraction, streaming_path
                            )
                            if drain_owned:
                                should_skip_extraction = True
                                streaming_path = drain_controller.extract_dir
                                self._say("log.direct_written", "success")
                                logger.info(
                                    f"[DRAIN] engaged+ok -> skipping extraction "
                                    f"(file already in {drain_controller.extract_dir})"
                                )
                            else:
                                should_skip_extraction = new_skip
                                logger.info(
                                    "[DRAIN] not engaged-ok -> existing MP extraction path "
                                    f"(skip={should_skip_extraction})"
                                )
                        except Exception as e:
                            logger.warning(f"[DRAIN] finalize decision raised -> MP fallback ({e})")

                    # === UNRAR OVERLAPPED EXTRACTION FINALIZE ===
                    # Complete, checksummed output already at the destination.
                    if unrar_overlap_ok and overlap_unrar is not None:
                        should_skip_extraction = True
                        streaming_path = overlap_unrar.extract_dir
                        self._say("log.extracted_during", "success")
                        logger.info(f"[UNRAR-OVERLAP] ok -> skipping extraction "
                                    f"(files already in {overlap_unrar.extract_dir})")

                    if not archive_ok:
                        should_skip_extraction = False
                        early_par2_result = None
                    if should_skip_extraction:
                        self._say("log.all_extracted_during", "success")
                        logger.info("Streaming extraction handled all archives, skipping post-processing extraction")

                    if not should_skip_extraction:
                        # Whatever wrote to the destination during the download did
                        # not finish the job: the regular extraction starts from zero.
                        self._feed.final_reset()
                    self._say("log.pp_started", "info")
                    logger.info("Starting post-processing...")
                    # PAR2 is redundant when the transfer itself proved the data
                    # intact (all yEnc CRCs OK), or when flux-tendu already
                    # CRC-verified the extracted inner file against the RAR header.
                    _drain_verified = bool((getattr(drain_result, "engaged", False)
                                            and getattr(drain_result, "ok", False))
                                           or unrar_overlap_ok)
                    # ... or when the only missing articles belong to PAR2
                    # recovery volumes (archive releases: the volumes stay on
                    # the scratch disk and are deleted with it).
                    try:                        # the quick check reads the PAR2 index: it must be one of the files
                        from ..core.turbo_engine_v2 import is_recovery_volume as _is_vol
                        _has_index = any(str(n).lower().endswith(".par2") and not _is_vol(str(n))
                                         for n in (getattr(metadata, "filenames", None) or []))
                    except Exception:
                        _has_index = False
                    _payload_ok = bool(getattr(self, "_dl_payload_clean", False) and _has_index
                                       and not direct_to_destination)
                    _agg = getattr(self, "_mp_last_agg", None) or {}
                    _st = getattr(self._turbo_engine, "_stats", None)
                    logger.info(
                        f"[PAR2] download_clean={self._dl_clean} payload_clean={_payload_ok} "
                        f"drain_verified={_drain_verified} "
                        f"missing={_agg.get('missing', getattr(_st, 'missing', 0))} "
                        f"(in recovery volumes: {_agg.get('missing_recovery', getattr(_st, 'missing_recovery', 0))}) "
                        f"errors={_agg.get('errors', getattr(_st, 'errors', 0))}")
                    self._run_post_processing(
                        nzb_path, nzb_metadata=metadata,
                        early_par2_result=early_par2_result,
                        download_size=self._state.downloaded_bytes,
                        download_duration=elapsed,
                        direct_to_destination=direct_to_destination,
                        actual_download_dir=download_dir,
                        skip_extraction=should_skip_extraction,
                        streaming_extract_path=streaming_path if should_skip_extraction else None,
                        download_clean=bool(archive_ok and (self._dl_clean or _drain_verified or _payload_ok))
                    )
                    # A repair done on the scratch disk (direct path) still counts.
                    if direct_par2_repaired and self._last_pp_result is not None:
                        try:
                            self._last_pp_result.par2_repaired = True
                        except Exception:
                            pass
                    logger.info("Post-processing finished")
                else:
                    # Never leave completed downloads in a disposable location.
                    published = job.publish(nzb_path.stem)
                    self._say("log.raw_completed", "success", path=published)
                    self._finish_release("done", dest=str(published),
                                         files=sum(f.is_file() for f in published.iterdir()),
                                         size=self._state.downloaded_bytes)
            else:
                # Download incomplete - but we can try PAR2 repair!
                logger.warning("Download returned False - attempting PAR2 repair...")
                self._queue_info_var.set("Download incomplete - trying PAR2 repair...")
                self._say("log.incomplete", "warning")

                from ..core import failure_codes as _fc
                _agg = getattr(self, "_mp_last_agg", None) or {}
                _refused = (_agg.get("connect_failed", 0) > 0 if use_mp
                            else bool(getattr(self._turbo_engine, "connect_failed", False)))
                _server = (not self._stop_requested and _fc.classify_download_failure(
                    self._dl_last_bytes, _refused) == _fc.SERVER)
                if _server:
                    # Not one article: connection or credentials refused. There
                    # is nothing to repair; say so instead of a PAR2 error.
                    from . import model as _m
                    _msg = "No article received: the server refused the connection or the credentials"
                    logger.error(f"[SERVER] {_msg}")
                    self._say("log.server_refused", "error")
                    self._finish_release("failed", _m.Failure(_m.F_SERVER, _msg), message=_msg)
                # Still attempt post-processing with PAR2 repair
                elif cfg and cfg.postprocess.enabled:
                    # Get downloaded bytes for logging
                    if use_mp:
                        downloaded_bytes = _agg.get("bytes_downloaded", 0)
                        segments_ok = _agg.get("segments_written", 0)
                        segments_total = _agg.get("segments_total", 0)
                    else:
                        downloaded_bytes = _eng._stats.bytes_written
                        segments_ok = _eng._stats.segments_written
                        segments_total = _eng._stats.segments_total
                    logger.info("[INCOMPLETE] %d/%d segments, %.1f MB, attempting repair",
                                segments_ok, segments_total, downloaded_bytes / 1048576)

                    if direct_to_destination and direct_scratch_dir is not None \
                            and direct_final_dir is not None and direct_scratch_dir.exists():
                        # Direct release: repair on the scratch disk, THEN relocate
                        # (the files used to stay on the scratch disk, where the
                        # next download's purge would delete them).
                        logger.info("[INCOMPLETE] PAR2 on scratch, then relocation...")
                        self._dl_clean = False
                        download_dir, _direct_verified, _direct_repaired = \
                            self._relocate_direct_release(direct_scratch_dir, direct_final_dir, None)
                        self._prior_par2_repaired = bool(_direct_repaired)
                        self._run_post_processing(
                            nzb_path, nzb_metadata=metadata,
                            download_size=downloaded_bytes,
                            download_duration=elapsed,
                            direct_to_destination=True,
                            actual_download_dir=download_dir,
                            download_clean=bool(_direct_verified)
                        )
                        if _direct_repaired and self._last_pp_result is not None:
                            try:
                                self._last_pp_result.par2_repaired = True
                            except Exception:
                                pass
                    else:
                        # Attempt disk-based PAR2 repair
                        logger.info("[INCOMPLETE] Attempting disk-based PAR2 repair...")
                        self._run_post_processing(
                            nzb_path, nzb_metadata=metadata,
                            early_par2_result=(False, False, "Download incomplete"),
                            download_size=downloaded_bytes,
                            download_duration=elapsed,
                            direct_to_destination=direct_to_destination,
                            actual_download_dir=download_dir
                        )
                else:
                    # Post-processing disabled - just show warning
                    self._master.after(100, lambda: self._show_warning(
                        self._tr("msg.incomplete.title"), self._tr("msg.incomplete.text")))

            # Automation: post-process script hook (fires once per download attempt).
            try:
                pp = self._last_pp_result
                import time as _t
                final_end_ts = _t.monotonic()
                download_write_s = max(0.0, self._dl_last_inc_ts - self._dl_start_ts)
                total_s = max(0.0, final_end_ts - self._dl_start_ts) if self._dl_start_ts else 0.0
                # Resolve the final phase: relocation/fluxtendu set on self, else pp extraction.
                final_kind = self._final_kind or (getattr(pp, "final_kind", "") if pp else "")
                if final_kind == "extraction" and pp is not None:
                    final_bytes = getattr(pp, "final_write_bytes", 0)
                    final_s = getattr(pp, "final_write_s", 0.0)
                elif final_kind == "fluxtendu":
                    final_bytes = int(getattr(pp, "extracted_bytes", 0) if pp else 0)
                    final_s = self._final_s
                elif final_kind == "relocation":
                    final_bytes = self._final_bytes
                    final_s = self._final_s
                else:
                    final_bytes, final_s = 0, 0.0
                import sys as _sys
                freethreaded = not _sys._is_gil_enabled()
                from ..core.timing_metrics import build_timing
                _tm = build_timing(self._state.downloaded_bytes, download_write_s,
                                   final_kind, final_bytes, final_s, total_s)
                self._fire_post_script(self._build_script_context(
                    release=release_title,
                    nzb=nzb_path,
                    output_dir=str(published or download_dir),
                    extract_dir=(getattr(pp, "extract_path", "") if pp else ""),
                    success=bool(success),
                    repaired=(getattr(pp, "par2_repaired", False) if pp else False),
                    files_extracted=(getattr(pp, "files_extracted", 0) if pp else 0),
                    download_bytes=self._state.downloaded_bytes,
                    duration_s=download_write_s,           # tight download window (was `elapsed`)
                    segments_done=self._state.segments_done,
                    segments_total=(self._state.segments_total or getattr(self._state, "nzb_segments_total", 0)),
                    connections=cfg.server.connections,
                    num_processes=(self._mp_last_agg or {}).get("processes", 1),
                    # Real drain mode: engaged + ok means the inner file was
                    # streamed to the destination by the overlapped demux; aborted means it
                    # engaged then bailed (PAR2/CRC) and the extractor ran instead.
                    drain_engaged=bool((getattr(drain_result, "engaged", False)
                                        and getattr(drain_result, "ok", False))
                                       or unrar_overlap_ok),
                    drain_aborted=bool(drain_controller is not None
                                       and getattr(drain_controller, "aborted", False)),
                    dl_mbps=_tm["dl_mbps"], dl_s=_tm["dl_s"],
                    final_mbps=_tm["final_mbps"], final_s=_tm["final_s"],
                    final_kind=_tm["final_kind"], final_bytes=_tm["final_bytes"],
                    total_s=_tm["total_s"], freethreaded=freethreaded,
                ))
            except Exception as e:
                logger.warning(f"[POST-SCRIPT] hook error: {e}")

        except Exception as e:
            success = False
            logger.error(f"Download error: {e}")
            self._queue_info_var.set(f"Error: {e}")
            self._say("log.error", "error", error=e)
        finally:
            try:
                if job is not None:
                    # Preserve every unclaimed input (including archives kept by request).
                    if (not self._stop_requested and published is None
                            and job.owns_data() and any(job.data.iterdir())
                            and getattr(self._last_pp_result, "success", False)):
                        saved = job.publish(nzb_path.stem)
                        self._say("log.raw_completed", "success", path=saved)
                    job.close(discard=self._stop_requested)
            except Exception:
                logger.exception("Could not finalize the private working folder. Inputs preserved.")
            finally:
                self._work_job = self._job_config = None
                stack.close()
            # Every release ends with an outcome, whatever path it took.
            try:
                if self._feed.active:
                    from . import model as _m
                    if self._stop_requested:
                        self._finish_release("stopped", _m.Failure(_m.F_STOPPED))
                    elif locals().get("success"):
                        self._finish_release("done")
                    else:
                        self._finish_release("failed", _m.Failure("", self._journal_last[1]),
                                             message=self._journal_last[1])
            except Exception:
                pass
            self._state.is_downloading = False
            self._state.current_file = ""
            self._update_queue_info()
            # Next queued NZB starts right away (was a fixed 500 ms pause).
            self._master.after(0, self._start_next_download)

    def _run_post_processing(
        self,
        nzb_path: Path,
        early_par2_result: Optional[Tuple[bool, bool, str]] = None,
        download_size: int = 0,
        download_duration: float = 0.0,
        direct_to_destination: bool = False,
        actual_download_dir: Optional[Path] = None,
        skip_extraction: bool = False,
        streaming_extract_path: Optional[Path] = None,
        download_clean: bool = False,
        nzb_metadata=None,
    ) -> None:
        """
        Run PAR2 verification and extraction.

        download_clean: the transfer was proven intact, so the PAR2 pass can be
        skipped when all protected files are present (see PostProcessor.process).

        Args:
            nzb_path: Path to NZB file
            early_par2_result: Optional (verified, repaired, message) from streaming PAR2
            download_size: Total bytes downloaded
            download_duration: Download time in seconds
            direct_to_destination: If True, files were downloaded directly to final location
            actual_download_dir: Actual directory where files were downloaded
            skip_extraction: If True, skip archive extraction (streaming already did it)
            streaming_extract_path: Path where streaming extractor put files
        """
        cfg = getattr(self, "_job_config", None) or self._config
        logger.info(f"=== _run_post_processing called for {nzb_path.name} ===")
        try:
            from ..core.post_processor import PostProcessor
            logger.info("PostProcessor imported successfully")

            self._queue_info_var.set("Post-processing...")
            logger.info(f"Starting post-processing for {nzb_path.name}")

            # Get download directory (use actual if provided, else config)
            download_dir = actual_download_dir or self._work_job.data
            extract_dir = Path(cfg.postprocess.extract_dir)

            if direct_to_destination:
                logger.info(f"DIRECT-TO-DESTINATION mode: files already at {download_dir}")

            # Smooth progress animation state
            pp_bytes_seen = [False]      # the extraction reports real bytes (UnRAR path)
            pp_current_progress = [0.0]  # Use list for mutable closure
            pp_target_progress = [0.0]
            pp_animation_id = [None]

            def animate_progress():
                """Smoothly animate progress bar toward target value."""
                if not self._state.is_post_processing:
                    return

                current = pp_current_progress[0]
                target = pp_target_progress[0]

                if abs(target - current) < 0.1:
                    # Close enough, snap to target
                    pp_current_progress[0] = target
                else:
                    # Move 15% of remaining distance (smooth easing)
                    pp_current_progress[0] = current + (target - current) * 0.15

                # Update UI
                display_val = pp_current_progress[0]
                self._progress_var.set(display_val)
                self._percent_var.set(f"{display_val:5.1f}%")

                # Continue animation
                if self._state.is_post_processing:
                    pp_animation_id[0] = self._master.after(30, animate_progress)

            def progress_callback(msg: str, percent: float):
                """Handle progress updates from post-processor."""
                try:                                    # new interface: extraction after reception
                    if "extract" in str(msg).lower() and percent >= 0 and not pp_bytes_seen[0]:
                        self._feed.final(percent=max(0.0, min(100.0, (percent - 50.0) * 2.5)), kind="extract")
                except Exception:
                    pass
                def update_ui():
                    self._queue_info_var.set(f"PP: {msg}")
                    if percent >= 0:
                        pp_target_progress[0] = percent
                        self._state.progress_percent = percent
                        # Start animation if not running
                        if pp_animation_id[0] is None:
                            animate_progress()
                self._master.after(0, update_ui)
                logger.debug(f"PP Progress: {msg} ({percent}%)")

            # Enter post-processing mode - prevents _update_ui from overwriting progress
            self._state.is_post_processing = True

            # Reset progress bar for post-processing (on main thread)
            def init_pp_ui():
                pp_current_progress[0] = 0.0
                pp_target_progress[0] = 0.0
                self._state.progress_percent = 0
                self._progress_var.set(0)
                self._percent_var.set("  0.0%")
                self._queue_info_var.set("PP: Starting...")
            self._master.after(0, init_pp_ui)

            logger.info(f"Download dir: {download_dir}")
            logger.info(f"Extract dir: {extract_dir}")
            logger.info(f"PAR2 path: {cfg.postprocess.par2_path or 'auto-detect'}")
            logger.info(f"7z path: {cfg.postprocess.sevenzip_path or 'auto-detect'}")
            if early_par2_result:
                logger.info(f"Early PAR2 result: {early_par2_result}")

            # For direct-to-destination, download_dir and extract_dir are the same
            effective_extract_dir = download_dir if direct_to_destination else extract_dir

            processor = PostProcessor(
                download_dir=download_dir,
                extract_dir=effective_extract_dir,
                par2_path=cfg.postprocess.par2_path or None,
                sevenzip_path=cfg.postprocess.sevenzip_path or None,
                cleanup_after_extract=cfg.postprocess.cleanup_after_extract,
                on_progress=progress_callback
            )

            # par2cmdline-turbo: 0 = tuned for the machine and the release (par2_runner.tune_par2)
            processor.par2_threads = getattr(cfg.postprocess, "par2_threads", 0)
            processor.par2_memory_mb = getattr(cfg.postprocess, "par2_memory_mb", 0)
            logger.info(f"PostProcessor created. PAR2={processor.par2_path}, 7z={processor.sevenzip_path}")
            logger.info(f"Calling processor.process(direct_to_destination={direct_to_destination}, skip_extraction={skip_extraction})...")

            # Expose the processor so STOP can cancel it (and don't even start if
            # STOP was pressed between download and here).
            self._active_processor = processor
            if self._stop_requested:
                logger.info("[STOP] Skipping post-processing (stop requested)")
                return None

            # New interface: the PAR2 pass as it runs, and the bytes really
            # written by the extraction (rate, curve, time left).
            processor.par2_event_cb = self._feed.par2_event

            def _extract_bytes(_done: int, _total: int) -> None:
                pp_bytes_seen[0] = True
                self._feed.final(done_bytes=_done, total_bytes=_total, kind="extract")
            processor.extract_bytes_cb = _extract_bytes

            # Pass early PAR2 result to skip re-verification if already done
            result = processor.process(
                nzb_path,
                early_par2_result=early_par2_result,
                direct_to_destination=direct_to_destination,
                skip_extraction=skip_extraction,
                download_clean=download_clean,
                nzb_metadata=nzb_metadata,
            )
            self._last_pp_result = result
            try:                                        # new interface: what the verification did
                from . import model as _m
                if result.par2_repaired:
                    self._feed.par2_state(_m.PAR2_REPAIRED, result.blocks_needed)
                elif result.success and result.par2_verified:
                    # a full pass ran (and found nothing) or the transfer had proved it all
                    self._feed.par2_state(_m.PAR2_VERIFIED if getattr(processor, "last_par2", None) is not None
                                          else _m.PAR2_NOT_NEEDED)
                elif result.reason_code == "par2_unrepairable":
                    self._feed.par2_state(_m.PAR2_IMPOSSIBLE,
                                          max(0, result.blocks_needed - result.blocks_available))
            except Exception:
                pass

            # If streaming extraction handled files, update result path
            if skip_extraction and streaming_extract_path and streaming_extract_path.exists():
                result.extract_path = streaming_extract_path
                # Count extracted files
                result.files_extracted = sum(1 for _ in streaming_extract_path.rglob('*') if _.is_file())

            logger.info(f"processor.process() returned: success={result.success}, msg={result.message}")

            if result.success:
                # Build concise status message
                msg = f"Done! {result.files_extracted} files"
                if result.par2_repaired:
                    msg += " (repaired)"
                self._queue_info_var.set(msg)
                logger.info(f"Post-processing completed: {result.message}")

                # Log success with details
                log_msg = f"Completed: {result.files_extracted} file(s)"
                if result.par2_repaired:
                    log_msg += " (PAR2 repaired)"
                if result.extract_path:
                    log_msg += f" -> {result.extract_path.name}"
                self._say("log.completed_repaired" if result.par2_repaired else "log.completed", "success",
                          count=result.files_extracted,
                          dest=(f" → {result.extract_path.name}" if result.extract_path else ""))

                # The end card of the window replaces the former summary popup.
                _dest = result.extract_path or (actual_download_dir if direct_to_destination else None)
                _repaired = bool(result.par2_repaired or getattr(self, "_prior_par2_repaired", False))
                if _repaired and not result.par2_repaired:
                    self._feed.par2_state(_m.PAR2_REPAIRED)
                self._finish_release("repaired" if _repaired else "done",
                                     files=result.files_extracted, dest=str(_dest or ""),
                                     size=int(result.extracted_bytes or result.final_write_bytes or 0))
            else:
                self._queue_info_var.set(f"PP Error: {result.message[:30]}")
                logger.error(f"Post-processing failed: {result.message}")
                self._say("log.pp_failed", "error", message=result.message)
                _kept, _kept_bytes = self._keep_failed_release(nzb_path.stem)
                # The failure card of the window explains it (no popup).
                from . import model as _m
                if self._stop_requested or result.reason_code == "stopped":
                    self._finish_release("stopped", _m.Failure(_m.F_STOPPED))
                else:
                    self._finish_release("failed", _m.Failure(
                        result.reason_code or "", result.message,
                        articles_done=self._state.segments_done,
                        articles_total=(self._state.nzb_segments_total or self._state.segments_total),
                        blocks_needed=result.blocks_needed, blocks_available=result.blocks_available,
                        disk=result.disk, kept_dir=str(_kept or ""), kept_bytes=int(_kept_bytes or 0),
                        dest_touched=bool(getattr(result, "dest_touched", False))),
                        message=result.message)

        except ImportError as e:
            logger.warning(f"Post-processor not available: {e}")
            self._queue_info_var.set("Complete (no PP)")
        except Exception as e:
            logger.exception(f"Post-processing error: {e}")
            self._queue_info_var.set(f"PP Error: {str(e)[:30]}")
            self._say("log.pp_error", "error", error=e)
            try:                                # never recorded as a success by the catch-all
                from . import model as _m2
                self._finish_release("failed", _m2.Failure("", str(e)), message=str(e))
            except Exception:
                pass
        finally:
            # Exit post-processing mode
            self._state.is_post_processing = False

    def _init_engine(self) -> None:
        """Initialize TurboEngineV2."""
        from ..core.turbo_engine_v2 import TurboEngineV2
        from ..core.fast_nntp import ServerConfig

        cfg = getattr(self, "_job_config", None) or self._config
        if not cfg:
            return

        try:
            self._queue_info_var.set(f"Connecting...")

            server_config = ServerConfig(
                host=cfg.server.host,
                port=cfg.server.port,
                username=cfg.server.username,
                password=cfg.server.password,
                use_ssl=cfg.server.use_ssl,
                connections=cfg.server.connections,
                timeout=cfg.server.timeout
            )

            output_dir = self._work_job.data
            output_dir.mkdir(parents=True, exist_ok=True)

            self._turbo_engine = TurboEngineV2(
                server_config=server_config,
                output_dir=output_dir,
                download_threads=cfg.server.connections,
                on_progress=self._on_progress,
                **cfg.turbo.engine_kwargs(),
                **cfg.turbo.spool_kwargs(),
            )

            # Opening sockets belongs to download_nzb, once the release is known.
            self._state.connections_active = 0
            self._state.connections_total = cfg.server.connections

        except Exception as e:
            logger.error(f"Init failed: {e}")
            self._turbo_engine = None
            self._queue_info_var.set(f"Connection failed")
            self._say("log.connect_failed", "error", error=e)

    def _parse_nzb_size(self, nzb_path: Path, overview=None) -> None:
        """Publish the same counts used for scheduling and space checks."""
        try:
            if overview is None:
                from ..core.nzb_parser import scan_nzb
                overview = scan_nzb(nzb_path)
            total_bytes, segment_count, payload = overview.totals
            self._payload_estimate = int(payload / 1.03) if payload > 0 else 0

            self._state.total_bytes = total_bytes
            self._state.segments_total = segment_count
            self._state.nzb_segments_total = segment_count  # Store separately, never overwritten
            logger.info(f"NZB parsed: {segment_count} segments, {total_bytes} bytes")
        except Exception as e:
            logger.error(f"Error parsing NZB: {e}")
            self._state.total_bytes = 0
            self._state.segments_total = 0
            self._state.nzb_segments_total = 0

    def _on_progress(self, stats) -> None:
        """Progress callback."""
        # Don't update if download marked as complete
        if self._download_complete:
            return

        # Don't update speed if paused
        if hasattr(self, '_is_paused') and self._is_paused:
            return

        import time as _t
        _b = int(getattr(stats, "bytes_downloaded", 0) or 0)
        if _b > self._dl_last_bytes:
            self._dl_last_bytes = _b
            self._dl_last_inc_ts = _t.monotonic()

        # Smooth the displayed download speed from CUMULATIVE bytes. This works
        # in both single-process and multiprocess modes (in MP the main engine's
        # own _speed_tracker is idle), and a longer window + low EMA alpha damps
        # the per-segment/per-poll jitter so the graph stops swinging.
        tracker = getattr(self, '_gui_speed', None)
        if tracker is None:
            from ..core.turbo_engine_v2 import SpeedTracker
            tracker = self._gui_speed = SpeedTracker(window_seconds=8.0, alpha=0.10)
        tracker.update(int(getattr(stats, 'bytes_downloaded', 0)))
        self._state.speed_mbps = tracker.speed_mbps

        if getattr(self, '_turbo_engine', None):
            try:
                if getattr(self, "_mp_last_agg", None) is None:
                    from ..core.unbuffered_writer import set_spool_pressure
                    held, budget = self._turbo_engine.spool_usage()
                    set_spool_pressure(100 * held // max(1, budget))
                self._state.queue_raw = self._turbo_engine._raw_queue.qsize()
                self._state.queue_write = self._turbo_engine._write_queue.qsize()
                self._state.connections_active = len([c for c in self._turbo_engine._connections if c and c.socket])
            except Exception:
                pass  # stale in MP mode / between downloads — keep previous values

        self._state.downloaded_bytes = stats.bytes_written
        self._state.segments_done = stats.segments_written

        # Use NZB-parsed segment total (engine's value is unreliable)
        # Only use engine value if we don't have NZB value
        if self._state.nzb_segments_total > 0:
            self._state.segments_total = self._state.nzb_segments_total
        elif stats.segments_total > self._state.segments_total:
            self._state.segments_total = stats.segments_total

        # Calculate progress based on segments
        if self._state.segments_total > 0:
            self._state.progress_percent = min(100.0, (self._state.segments_done / self._state.segments_total) * 100)
        elif self._state.total_bytes > 0:
            self._state.progress_percent = min(100.0, (self._state.downloaded_bytes / self._state.total_bytes) * 100)

        if self._state.speed_mbps > 0 and self._state.total_bytes > 0:
            remaining = self._state.total_bytes - self._state.downloaded_bytes
            self._state.eta_seconds = remaining / (self._state.speed_mbps * 1024 * 1024)
        else:
            self._state.eta_seconds = 0

    def _toggle_pause(self) -> None:
        """Toggle pause/resume."""
        if not self._turbo_engine:
            return

        if hasattr(self, '_is_paused') and self._is_paused:
            # Resume
            if hasattr(self._turbo_engine, 'resume'):
                self._turbo_engine.resume()
            _ev = getattr(self, "_mp_pause_event", None)
            if _ev is not None:                 # multiprocess: the workers hold the engine
                _ev.clear()
            self._is_paused = False
            self._feed.paused(False)
            self._pause_btn.config(text="Pause")
            self._queue_info_var.set("Resumed")
        else:
            # Pause
            if hasattr(self._turbo_engine, 'pause'):
                self._turbo_engine.pause()
            _ev = getattr(self, "_mp_pause_event", None)
            if _ev is not None:
                _ev.set()
            self._is_paused = True
            self._feed.paused(True)
            self._state.speed_mbps = 0  # Reset speed display
            # Update graph to show zero speed when paused
            if self._speed_graph:
                self._speed_graph.update_speed(0.0)
            self._pause_btn.config(text="Resume")
            self._queue_info_var.set("Paused")

    def _stop_download(self) -> None:
        """Stop download — abort EVERY stage (download, MP child procs, post-processing)."""
        self._stop_requested = True

        # 1. Multiprocess download: terminate the child processes. Signalled
        #    from a thread of its own: this runs on the interface thread, and a
        #    cross-process event can block (it did, for ever, once the worker
        #    had exited: see mp_engine._watch_stop).
        ev = self._mp_stop_event
        if ev is not None:
            def _signal(e=ev):
                try:
                    e.set()
                except Exception:
                    pass
            threading.Thread(target=_signal, name="DLER-StopSignal", daemon=True).start()

        # 2. Single-process engine.
        if self._turbo_engine:
            if hasattr(self._turbo_engine, 'stop'):
                try: self._turbo_engine.stop()
                except Exception: pass
            if hasattr(self._turbo_engine, 'disconnect'):
                try: self._turbo_engine.disconnect()
                except Exception: pass
            self._turbo_engine = None

        # 3. Post-processing: ask it to stop, AND hard-kill any in-flight tool
        #    subprocess — a blocking subprocess.run (par2/7z/unrar) won't honour
        #    the flag mid-call, so terminate the external process directly.
        if self._active_processor is not None and hasattr(self._active_processor, 'stop'):
            try: self._active_processor.stop()
            except Exception: pass
        # Only the tools THIS program started (a taskkill by image name used to
        # end every 7z.exe of the machine, and never knew par2.exe).
        try:
            from ..core import child_procs
            child_procs.kill_all()
        except Exception:
            pass

        # Reset state
        self._state.is_downloading = False
        self._state.speed_mbps = 0
        self._state.progress_percent = 0
        self._state.eta_seconds = 0
        self._state.current_file = ""
        self._is_paused = False

        # Update graph to show zero speed
        if self._speed_graph:
            self._speed_graph.update_speed(0.0)

        self._download_queue.clear()
        self._say("log.stopped", "warning")
        self._stop_btn.config(state="disabled")
        self._pause_btn.config(state="disabled", text="Pause")
        self._queue_info_var.set("Stopped")

    def _show_warning(self, title: str, message: str) -> None:
        """Show a warning dialog to the user."""
        messagebox.showwarning(title, message)

    def _show_post_process_warnings(self, result) -> None:
        """Show post-processing warnings to user."""
        from ..core.post_processor import WarningType

        warnings_text = []
        for warning_type, warning_msg in result.warnings:
            if warning_type == WarningType.ANTIVIRUS_BLOCK:
                warnings_text.append(f"ANTIVIRUS WARNING:\n{warning_msg}")
            elif warning_type == WarningType.PAR2_REPAIR_NEEDED:
                warnings_text.append(f"REPAIR INFO:\n{warning_msg}")
            else:
                warnings_text.append(warning_msg)

        if warnings_text:
            full_message = "\n\n".join(warnings_text)
            self._master.after(100, lambda: messagebox.showwarning(
                self._tr("msg.warnings.title"), full_message))

    def _force_100_percent(self) -> None:
        """Force progress to 100% on main thread."""
        self._state.progress_percent = 100.0
        self._progress_var.set(100.0)
        self._percent_var.set("100.0%")

    def _update_pp_progress(self, percent: float) -> None:
        """Update progress bar during post-processing."""
        self._state.progress_percent = percent
        self._progress_var.set(percent)
        self._percent_var.set(f"{percent:5.1f}%")

    def _schedule_update(self) -> None:
        """Schedule UI update."""
        self._update_ui()
        self._update_job = self._master.after(100, self._schedule_update)

    def _update_ui(self) -> None:
        """Refresh the window (at the configured rate) and the tray tooltip."""
        import time as _t
        now = _t.monotonic()
        try:
            rate = max(250, int(getattr(self._config.ui, "refresh_rate_ms", 500) or 500)) if self._config else 500
        except Exception:
            rate = 500
        if (now - self._last_view_refresh) * 1000.0 >= rate:
            self._last_view_refresh = now
            try:
                self._sync_feed()
            except Exception as e:
                logger.debug(f"[VIEW] sync skipped: {e}")
            if now - self._last_theme_check >= 2.0:          # "Auto" follows Windows
                self._last_theme_check = now
                self._apply_ui_settings()
            self._view.refresh()
        self._update_tray_tooltip()

    def run(self) -> None:
        """Start application."""
        # Start minimized to tray if requested
        if self._start_minimized and self._system_tray and self._system_tray.is_running:
            self._master.withdraw()
            logger.info("Started minimized to system tray")

        # Centre the window ourselves and run the Tk loop directly: the theme
        # library's own run() would pin the minimum size to the current size
        # (the window must be able to shrink to 640 px high).
        try:
            self._master.update_idletasks()
            k = getattr(self, "_ui_scale", 1.0)
            w = round(760 * k)
            h = min(round(860 * k), max(round(640 * k), self._master.winfo_screenheight() - 120))
            x = max(0, (self._master.winfo_screenwidth() - w) // 2)
            y = max(0, (self._master.winfo_screenheight() - h) // 2 - 20)
            self._master.geometry(f"{w}x{h}+{x}+{y}")
            self._master.minsize(w, round(640 * k))
        except Exception:
            pass
        # Once the window is on screen: its title bar in the colours of the theme.
        self._master.after(30, self._apply_ui_settings)
        self._master.mainloop()

    # =========================================================================
    # System Tray Methods
    # =========================================================================

    def _setup_system_tray(self) -> None:
        """Initialize system tray icon."""
        if not HAS_SYSTEM_TRAY:
            logger.debug("System tray not available (pystray not installed)")
            return

        try:
            logo_path = self._get_logo_path()
            self._system_tray = SystemTrayManager(
                icon_path=logo_path,
                on_show=self._show_window,
                on_quit=self._quit_app,
                on_pause=self._toggle_pause,
                on_resume=self._toggle_pause,
            )
            if self._system_tray.start():
                logger.info("System tray initialized")
                self._apply_ui_settings()               # menu texts in the interface language
            else:
                logger.warning("Failed to start system tray")
        except Exception as e:
            logger.error(f"Error setting up system tray: {e}")
            self._system_tray = None

    def _on_window_close(self) -> None:
        """Handle window close button (X) click."""
        # Check if we should minimize to tray instead of closing
        if (self._config and self._config.ui.minimize_to_tray and
                self._system_tray and self._system_tray.is_running):
            self._minimize_to_tray()
        else:
            self._quit_app()

    def _minimize_to_tray(self) -> None:
        """Minimize window to system tray."""
        self._master.withdraw()
        logger.debug("Window minimized to tray")

    def _show_window(self) -> None:
        """Show/restore window from system tray."""
        self._master.deiconify()
        self._master.lift()
        self._master.focus_force()
        logger.debug("Window restored from tray")

    def _busy(self) -> bool:
        """A release is being received, verified or extracted."""
        t = getattr(self, "_work_thread", None)
        return bool(t is not None and t.is_alive())

    def _quit_app(self) -> None:
        """Quit application completely."""
        if self._busy():
            # Quitting interrupts the work: say so, and do it cleanly if confirmed
            # (the tools are stopped, a half-written extraction is removed).
            try:
                if not messagebox.askyesno(self._tr("msg.quit_busy.title"),
                                           self._tr("msg.quit_busy.text"),
                                           default=messagebox.NO, icon=messagebox.WARNING):
                    return
            except Exception:
                pass
            try:
                self._stop_download()
                t = self._work_thread
                if t is not None:
                    t.join(5.0)             # lets the extraction remove what it had started
            except Exception:
                pass
        logger.info("Application shutting down...")
        self._stop_watch_folder()
        self._stop_ingest_api()

        # Stop system tray
        if self._system_tray:
            self._system_tray.stop()

        # Cancel scheduled updates
        if self._update_job:
            self._master.after_cancel(self._update_job)

        # Stop any running download
        if self._turbo_engine:
            try:
                self._turbo_engine.cancel()
            except Exception:
                pass

        # Destroy window
        try:
            self._master.quit()
            self._master.destroy()
        except Exception:
            pass

    def _update_tray_tooltip(self) -> None:
        """Update system tray tooltip with current status."""
        if not self._system_tray or not self._system_tray.is_running:
            return

        if self._state.is_post_processing:
            tooltip = self._tr("tray.processing")
        elif self._state.is_downloading:
            try:
                rate = self._view.tr.rate(self._state.speed_mbps * 1024 * 1024)
            except Exception:
                rate = ""
            tooltip = self._tr("tray.receiving", rate=rate, percent=f"{self._state.progress_percent:.0f}")
        else:
            tooltip = self._tr("tray.ready")

        self._system_tray.update_tooltip(tooltip)


def main():
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    app = DLERApp()
    app.run()


if __name__ == "__main__":
    main()
