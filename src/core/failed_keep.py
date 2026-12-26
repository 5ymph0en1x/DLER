"""Keep and reclaim only marked failures inside a locked DLER workspace."""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

from .workspace import (KEEP_DIR, KEPT_MARK, WorkArea, WorkJob, _check_path,
                        _stamp, owned, safe_tree, unique_target)

logger = logging.getLogger(__name__)
_FORBIDDEN = '<>:"/\\|?*'
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


def _folder_name(release_name) -> str:
    text = "".join("_" if (c in _FORBIDDEN or ord(c) < 32) else c for c in str(release_name or ""))
    text = text.strip(" .")[:120].strip(" .")
    if not text:
        return "release"
    return "_" + text if text.split(".")[0].upper() in _RESERVED else text


def _tree_size(path: Path) -> int:
    total = 0
    try:
        if path.is_file():
            return path.stat().st_size
        for p in path.rglob("*"):
            try:
                if p.is_file() and p != path / KEPT_MARK:
                    total += p.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def kept_size(kept_dir) -> int:
    """Bytes held by one kept release (0 when it does not exist)."""
    return _tree_size(Path(kept_dir)) if kept_dir else 0


def purge_scratch(workspace) -> Tuple[int, int]:
    """Legacy bare paths are never a deletion capability."""
    if not isinstance(workspace, WorkArea):
        return 0, 0
    return workspace.reclaim()


def keep_failed_release(job, release_name, retries: int = 10, wait: float = 0.1
                        ) -> Tuple[Optional[Path], int]:
    """Only move files from the active job. Never sweep the configured parent."""
    if not isinstance(job, WorkJob) or not job.owns_data() or not safe_tree(job.data):
        return None, 0
    try:
        entries = list(job.data.iterdir())
        if not entries:
            return None, 0
        base = job.workspace.area / KEEP_DIR
        base.mkdir(exist_ok=True)
        _check_path(base)
        target = unique_target(base, release_name)
        target.mkdir()
        _stamp(target, KEPT_MARK, "failed")
        for f in entries:
            for attempt in range(max(1, retries)):
                if not job.owns_data() or not owned(target, KEPT_MARK, "failed"):
                    return None, 0
                try:
                    f.rename(target / f.name)
                    break
                except OSError:
                    if attempt + 1 < retries:
                        time.sleep(wait)
                    else:
                        logger.warning("Locked file left in original job directory")
        return target, kept_size(target)
    except OSError as exc:
        logger.warning("Failed files preserved in their current location: %s", exc)
        return None, 0


def _kept(workspace):
    if not isinstance(workspace, WorkArea) or not workspace.valid():
        return []
    base = workspace.area / KEEP_DIR
    try:
        _check_path(base)
        return sorted((d for d in base.iterdir() if owned(d, KEPT_MARK, "failed")),
                      key=lambda d: d.stat().st_mtime)
    except OSError:
        return []


def discard_kept(kept_dir, workspace=None) -> bool:
    if not kept_dir or not isinstance(workspace, WorkArea) or not workspace.valid():
        return False
    path = Path(kept_dir)
    if (path.parent != workspace.area / KEEP_DIR or path.name in ("", ".", "..")
            or not owned(path, KEPT_MARK, "failed") or not safe_tree(path)):
        return False
    try:
        shutil.rmtree(path)
        return True
    except OSError:
        return False


def prune_kept(workspace, keep_latest: int = 1) -> int:
    folders = _kept(workspace)
    limit = max(0, len(folders) - max(0, keep_latest))
    return sum(discard_kept(d, workspace) for d in folders[:limit])


def make_room(workspace, needed_bytes, free_bytes=None) -> list[str]:
    removed = []
    try:
        needed = int(needed_bytes)
        free_bytes = free_bytes or (lambda path: shutil.disk_usage(path).free)
        for old in _kept(workspace):
            if needed <= 0 or free_bytes(str(workspace.area)) >= needed:
                break
            if discard_kept(old, workspace):
                removed.append(str(old))
    except (OSError, ValueError, TypeError):
        pass
    return removed
