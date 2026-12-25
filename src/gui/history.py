"""History of processed releases (``~/.dler/history.json``).

No Tk. The file is display data shared between runs — and possibly between
two running copies of the program:

* reading never raises: a missing, empty, truncated or foreign file gives an
  empty history, a value of the wrong type is repaired or its entry dropped,
  and a file that cannot be understood is kept aside, never overwritten;
* every change is applied to what is ON DISK at that moment (re-read, then
  written through a temporary file), under a lock: two threads or two
  program instances do not erase each other's entries;
* a write that fails loses nothing: the change stays in memory, is replayed
  on the next write, and the caller is told (``False``);
* fields and sections written by a newer version are preserved.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class HistoryEntry:
    id: str
    name: str
    size_bytes: int = 0
    outcome: str = ""           # "done" | "repaired" | "failed" | "stopped"
    reason_code: str = ""       # model.F_* when outcome is "failed"
    message: str = ""
    receive_s: float = 0.0      # duration of each stage
    verify_s: float = 0.0
    final_s: float = 0.0
    total_s: float = 0.0
    dest_path: str = ""
    nzb_path: str = ""          # for "Retry"
    kept_dir: str = ""          # files of a failed release put aside
    seen: bool = True           # False: a failure the user has not looked at yet
    ended_at: str = ""          # ISO 8601
    # what the end and failure cards need to be shown again later
    final_kind: str = ""        # "extract" | "move"
    files_count: int = 0
    verify_offset_s: float = 0.0    # when each stage started, from the start of the release
    final_offset_s: float = 0.0
    articles_done: int = 0
    articles_total: int = 0
    blocks_needed: int = 0
    blocks_available: int = 0
    disk: str = ""
    kept_bytes: int = 0
    # fields written by a newer version: kept as they are, written back untouched
    extra: Dict[str, object] = field(default_factory=dict)


_TYPES = {f.name: f.type for f in fields(HistoryEntry)}
_FIELDS = set(_TYPES) - {"extra"}
_DEFAULTS = {f.name: f.default for f in fields(HistoryEntry) if f.name not in ("id", "name", "extra")}


def new_id() -> str:
    return uuid.uuid4().hex


def _norm(path) -> str:
    return str(path).replace("/", "\\").rstrip("\\").lower()


class _Bad(Exception):
    """A value that cannot be turned into its field's type."""


def _as(kind: str, value, default):
    if value is None:
        return default
    if kind == "str":
        return value if isinstance(value, str) else str(value)
    if kind == "bool":
        return value if isinstance(value, bool) else default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _Bad(value)
    return int(value) if kind == "int" else float(value)


def _coerce(item) -> Optional[HistoryEntry]:
    """A well-typed entry from a JSON object (or from an entry's dict), or
    None when it cannot be one."""
    if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
        return None
    try:
        known = {"id": str(item["id"]), "name": str(item["name"])}
        for name, default in _DEFAULTS.items():
            known[name] = _as(_TYPES[name], item.get(name), default)
    except _Bad:
        return None
    extra = dict(item["extra"]) if isinstance(item.get("extra"), dict) else {}
    extra.update({k: v for k, v in item.items() if k not in _TYPES})
    return HistoryEntry(**known, extra=extra)


def _to_json(e: HistoryEntry) -> dict:
    d = asdict(e)
    extra = d.pop("extra") or {}
    return {**extra, **d}


Mutation = Callable[[List[HistoryEntry]], List[HistoryEntry]]


class HistoryStore:
    def __init__(self, path, limit: int = 200):
        self.path = Path(path)
        self.limit = max(1, int(limit))
        self._lock = threading.RLock()
        self._pending: List[Mutation] = []      # changes not on disk yet (a write failed)
        self._top: Dict[str, object] = {}       # top-level keys we do not know, kept as they are
        status, entries = self._read_disk()
        self._entries: List[HistoryEntry] = entries[:self.limit]

    # -- reading -----------------------------------------------------------
    def _read_disk(self) -> Tuple[str, List[HistoryEntry]]:
        """("ok" | "missing" | "busy" | "bad", entries). "busy": the file could
        not be read right now (locked) — it is NOT a bad file."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return "missing", []
        except OSError as e:
            logger.warning("history: cannot read %s right now (%s)", self.path, e)
            return "busy", []
        try:
            data = json.loads(raw.decode("utf-8-sig"))
            items = data["entries"] if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise ValueError("no 'entries' list")
        except Exception as e:                   # includes RecursionError on absurd nesting
            logger.warning("history: %s is not a history file (%s)", self.path, e)
            return "bad", []
        self._top = {k: v for k, v in data.items() if k != "entries"}
        return "ok", [e for e in map(_coerce, items) if e is not None]

    def entries(self) -> List[HistoryEntry]:
        """Newest first."""
        return list(self._entries)

    def unseen_failures(self) -> List[HistoryEntry]:
        return [e for e in self._entries if e.outcome == "failed" and not e.seen]

    def average_dest_rate(self, dest_root: str, n: int = 5, final_kind: str = "") -> Optional[float]:
        """Final-write rate (bytes/s) over the ``n`` latest successful releases
        written under ``dest_root``: total bytes over total seconds (a mean of
        rates would let one instant same-disk move drown real extractions).
        ``final_kind`` restricts to "extract" or "move". None when unknown."""
        root = _norm(dest_root) if dest_root else ""
        if not root:
            return None
        total_bytes, total_seconds, used = 0, 0.0, 0
        for e in self._entries:
            if e.outcome not in ("done", "repaired") or e.final_s <= 0 or e.size_bytes <= 0:
                continue
            if final_kind and e.final_kind != final_kind:
                continue
            dest = _norm(e.dest_path)
            if dest == root or dest.startswith(root + "\\"):
                total_bytes += e.size_bytes
                total_seconds += e.final_s
                used += 1
                if used >= n:
                    break
        return total_bytes / total_seconds if used and total_seconds > 0 else None

    # -- writing -----------------------------------------------------------
    def add(self, entry: HistoryEntry) -> bool:
        """Record a release. False when it could not be written to disk now
        (it is kept and written with the next change)."""
        clean = _coerce(asdict(entry))
        if clean is None:
            return False
        return self._apply(lambda es: [clean] + [e for e in es if e.id != clean.id])

    def update(self, entry_id: str, **changes) -> bool:
        """Change fields of one entry. False (nothing changed) when the entry
        or one of the fields does not exist, or a value has the wrong type."""
        if not changes or any(k not in _FIELDS for k in changes):
            return False
        found = []

        def change(es: List[HistoryEntry]) -> List[HistoryEntry]:
            out = []
            for e in es:
                if e.id == entry_id:
                    updated = _coerce({**asdict(e), **changes})
                    if updated is not None:
                        found.append(True)
                        e = updated
                out.append(e)
            return out

        with self._lock:
            if not any(e.id == entry_id for e in self._current()):
                return False
            ok = self._apply(change)
            return ok and bool(found)

    def _current(self) -> List[HistoryEntry]:
        """What the history is right now: the disk, plus our unwritten changes."""
        status, disk = self._read_disk()
        base = disk if status == "ok" else list(self._entries)
        if status == "ok":
            for fn in self._pending:
                base = fn(base)
        return base

    def _set_aside(self) -> None:
        """Keep a file we could not understand next to the new one."""
        for i in range(1000):
            target = self.path.with_name(self.path.name + (".bad" if i == 0 else f".bad{i}"))
            if not target.exists():
                os.rename(self.path, target)
                return

    def _apply(self, mutation: Mutation) -> bool:
        with self._lock:
            status, disk = self._read_disk()
            if status == "ok":
                base = disk
                for fn in self._pending:
                    base = fn(base)
            else:
                base = list(self._entries)       # already includes our pending changes
            entries = mutation(base)[:self.limit]
            self._entries = entries              # never forgotten, whatever happens below
            if status == "busy":                 # cannot see the file: writing could erase it
                self._pending.append(mutation)
                return False
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if status == "bad":
                    self._set_aside()
                version = self._top.get("v")
                doc = {**self._top,
                       "v": version if isinstance(version, int) and version >= 1 else 1,
                       "entries": [_to_json(e) for e in entries]}
                tmp.write_text(json.dumps(doc, ensure_ascii=True, indent=1, default=str), encoding="utf-8")
                os.replace(tmp, self.path)
            except Exception as e:
                logger.warning("history: cannot write %s (%s)", self.path, e)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                self._pending.append(mutation)
                return False
            self._pending.clear()
            return True
