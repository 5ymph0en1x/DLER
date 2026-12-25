"""Keep the files of a failed release aside instead of purging them.

The work folder is purged before every download, so a failure used to leave
nothing to examine. A failed release now moves, whole, into
``<work>/_echecs/<release>`` (same disk: a rename, not a copy), which the
purge skips. Nothing here raises: keeping files is a courtesy, it must never
break the queue.
"""
from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

KEEP_DIR = "_echecs"
_FORBIDDEN = '<>:"/\\|?*'
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


def _folder_name(release_name) -> str:
    text = "".join("_" if (c in _FORBIDDEN or ord(c) < 32) else c for c in str(release_name or ""))
    text = text.strip(" .")[:120].strip(" .")
    if not text:
        return "release"
    return "_" + text if text.upper() in _RESERVED else text


def _tree_size(path: Path) -> int:
    total = 0
    try:
        if path.is_file():
            return path.stat().st_size
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def kept_size(kept_dir) -> int:
    """Bytes held by one kept release (0 when it does not exist)."""
    return _tree_size(Path(kept_dir)) if kept_dir else 0


def purge_scratch(scratch) -> Tuple[int, int]:
    """Remove everything in the work folder except what was kept aside.
    Returns (entries removed, bytes freed by the files removed directly)."""
    try:
        root = Path(scratch)
        entries = list(root.iterdir()) if root.is_dir() else []
    except OSError:
        return 0, 0
    removed = freed = 0
    for entry in entries:
        if entry.name == KEEP_DIR:
            continue
        try:
            if entry.is_file() or entry.is_symlink():
                size = entry.stat().st_size
                entry.unlink()
                freed += size
                removed += 1
            elif entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed, freed


def keep_failed_release(scratch, release_name, retries: int = 10, wait: float = 0.1
                        ) -> Tuple[Optional[Path], int]:
    """Move everything in the work folder into ``_echecs/<release>``.

    Returns (the folder, bytes moved), or (None, 0) when there was nothing to
    keep. An entry that cannot be moved (still held open) stays where it is:
    the next purge takes it."""
    try:
        root = Path(scratch)
        entries = [e for e in root.iterdir() if e.name != KEEP_DIR] if root.is_dir() else []
    except OSError:
        return None, 0
    if not entries:
        return None, 0
    try:
        base = root / KEEP_DIR
        base.mkdir(exist_ok=True)
        name = _folder_name(release_name)
        target = base / name
        n = 2
        while target.exists():
            target = base / f"{name}-{n}"
            n += 1
        target.mkdir()
    except OSError as e:
        logger.warning("[KEEP] cannot create the keep folder in %s (%s)", scratch, e)
        return None, 0
    moved = 0
    for entry in entries:
        size = _tree_size(entry)
        for attempt in range(max(1, retries)):
            try:
                os.replace(entry, target / entry.name)
                moved += size
                break
            except OSError as e:
                if attempt + 1 >= max(1, retries):
                    logger.warning("[KEEP] left in place: %s (%s)", entry.name, e)
                else:
                    time.sleep(wait)
    if moved == 0 and not any(target.iterdir()):
        try:
            target.rmdir()
        except OSError:
            pass
        return None, 0
    return target, moved


def prune_kept(scratch, keep_latest: int = 1) -> int:
    """Delete all kept releases except the ``keep_latest`` most recent.
    Returns how many were deleted."""
    try:
        base = Path(scratch) / KEEP_DIR
        folders = [d for d in base.iterdir() if d.is_dir()] if base.is_dir() else []
        folders.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return 0
    deleted = 0
    for old in folders[max(0, keep_latest):]:
        shutil.rmtree(old, ignore_errors=True)
        if not old.exists():
            deleted += 1
    return deleted


def make_room(scratch, needed_bytes, free_bytes=None) -> list:
    """Delete kept failures, oldest first, until the work disk has
    ``needed_bytes`` free. Returns the folders deleted (as strings).

    Failures are kept until the user dismisses them; this is the one
    exception, so that old failures can never prevent a new download."""
    try:
        needed = int(needed_bytes)
        base = Path(scratch) / KEEP_DIR
        if needed <= 0 or not base.is_dir():
            return []
        if free_bytes is None:
            free_bytes = lambda p: shutil.disk_usage(p).free
        folders = sorted((d for d in base.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
    except (OSError, TypeError, ValueError):
        return []
    removed = []
    for old in folders:
        try:
            if free_bytes(str(scratch)) >= needed:
                break
        except Exception:
            break
        shutil.rmtree(old, ignore_errors=True)
        if not old.exists():
            removed.append(str(old))
    return removed


def discard_kept(kept_dir) -> bool:
    """Delete ONE kept release. Refuses anything that is not a direct child of
    a ``_echecs`` folder, so a wrong path can never delete user data."""
    if not kept_dir:
        return False
    try:
        path = Path(kept_dir)
        if path.parent.name != KEEP_DIR or not path.is_dir():
            return False
        shutil.rmtree(path, ignore_errors=True)
        return not path.exists()
    except OSError:
        return False
