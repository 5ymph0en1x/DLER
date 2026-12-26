"""Ownership and lifetime of private DLER work directories on Windows."""
from __future__ import annotations

import json
import logging
import msvcrt
import os
from pathlib import Path
import re
import shutil
import stat
import uuid

logger = logging.getLogger(__name__)
AREA = ".dler-workspace"
MARKER = ".dler-work"
JOB_MARK = ".dler-job"
KEPT_MARK = ".dler-kept"
KEEP_DIR = "_echecs"


class WorkError(OSError):
    pass


def _link(path: Path) -> bool:
    info = path.lstat()
    return bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_path(path: Path) -> None:
    for part in (*reversed(path.parents), path):
        if os.path.lexists(part) and _link(part):
            raise WorkError("A work path crosses a link or junction")


def work_path(value) -> Path:
    if not value or not str(value).strip():
        raise WorkError("Choose a non-empty absolute working folder")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or path == Path(path.anchor):
        raise WorkError("Choose an absolute working folder below the drive root")
    if any(part.lower().rstrip(" .") == AREA for part in path.parts):
        raise WorkError("Choose a working folder outside DLER's private area")
    _check_path(path)
    return path.resolve()


def check_layout(config) -> Path:
    root = work_path(config.download.work_dir)
    targets = []
    if config.postprocess.enabled:
        targets.append(config.postprocess.extract_dir)
    if config.watchfolder.enabled:
        targets.append(config.watchfolder.folder)
    for value in targets:
        target = Path(value)
        if not target.is_absolute():
            raise WorkError("Choose absolute destination and watch folders")
        target = target.resolve()
        if (root == target or (root / AREA).is_relative_to(target)
                or target.is_relative_to(root / AREA)):
            raise WorkError("Separate the working folder, destination and watch folder")
    return root


def _identity(folder: Path) -> dict:
    info = folder.stat()
    if not info.st_ino or not stat.S_ISDIR(info.st_mode):
        raise WorkError("No stable directory identifier")
    return {"path": os.path.normcase(str(folder.resolve())), "id": info.st_ino, "dev": info.st_dev}


def _stamp(folder: Path, marker: str, state: str) -> dict:
    identity = _identity(folder)
    with (folder / marker).open("x", encoding="utf-8") as f:
        json.dump({"dler": 1, "state": state, **identity}, f)
        f.flush()
        os.fsync(f.fileno())
    return identity


def owned(folder: Path, marker: str, state: str) -> bool:
    try:
        _check_path(folder)
        file = folder / marker
        if _link(file) or not file.is_file() or file.stat().st_size > 8192:
            return False
        return json.loads(file.read_text("utf-8")) == {"dler": 1, "state": state, **_identity(folder)}
    except (OSError, ValueError, RuntimeError):
        return False


def safe_tree(folder: Path) -> bool:
    """Never traverse junctions or other reparse points during cleanup."""
    try:
        _check_path(folder)
        todo = [folder]
        while todo:
            for entry in todo.pop().iterdir():
                if _link(entry):
                    return False
                if entry.is_dir():
                    todo.append(entry)
        return True
    except OSError:
        return False


def unique_target(parent: Path, label: str) -> Path:
    from .failed_keep import _folder_name
    name = _folder_name(label)
    path = parent / name
    suffix = 1
    while os.path.lexists(path):
        suffix += 1
        path = parent / f"{name}-{suffix}"
    return path


class WorkArea:
    """Only a newly created child can become ours. Never adopt the selected folder."""
    def __init__(self, path):
        self.root = work_path(path)
        self.area = self.root / AREA
        self._lock = None
        self._owner = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        _check_path(self.root)
        try:
            self.area.mkdir()
        except FileExistsError:
            pass
        else:
            (self.area / ".lock").write_bytes(b"0")
            _stamp(self.area, MARKER, "workspace")
        if not owned(self.area, MARKER, "workspace"):
            raise WorkError("Unrecognized .dler-workspace. Its contents were left intact.")
        self._owner = _identity(self.area)
        lock = self.area / ".lock"
        if _link(lock) or not lock.is_file():
            raise WorkError("Invalid working folder lock")
        handle = lock.open("r+b", buffering=0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            handle.close()
            raise WorkError("This working folder is already in use") from exc
        self._lock = handle
        return self

    def __exit__(self, *exc):
        if self._lock:
            self._lock.close()  # Closing the Windows file handle releases its byte-range lock.
            self._lock = None

    def valid(self) -> bool:
        try:
            return bool(self._lock and not self._lock.closed
                        and owned(self.area, MARKER, "workspace") and self._owner == _identity(self.area))
        except OSError:
            return False

    def new_job(self):
        if not self.valid():
            raise WorkError("Invalid working folder or lock")
        return WorkJob(self)

    def reclaim(self) -> tuple[int, int]:
        """Only retry jobs explicitly retired on an earlier run. Interrupted jobs survive."""
        if not self.valid():
            return 0, 0
        removed = freed = 0
        for path in self.area.iterdir():
            if not re.fullmatch(r"job-[0-9a-f]{32}", path.name):
                continue
            if (not self.valid() or not owned(path, JOB_MARK, "job")
                    or not owned(path, ".discard", "discard") or not safe_tree(path)):
                continue
            try:
                size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                if (not self.valid() or not owned(path, JOB_MARK, "job")
                        or not owned(path, ".discard", "discard")):
                    continue
                shutil.rmtree(path)
                removed += 1
                freed += size
            except OSError:
                logger.warning("Cannot finish removing retired work files")
        return removed, freed


class WorkJob:
    def __init__(self, workspace: WorkArea):
        self.workspace = workspace
        self.folder = workspace.area / ("job-" + uuid.uuid4().hex)
        self.folder.mkdir()
        self._owner = _stamp(self.folder, JOB_MARK, "job")
        self.data = self.folder / "data"
        self.data.mkdir()
        self._payload = _identity(self.data)

    def valid(self) -> bool:
        try:
            return (self.workspace.valid() and self.folder.parent == self.workspace.area
                    and owned(self.folder, JOB_MARK, "job") and self._owner == _identity(self.folder))
        except OSError:
            return False

    def owns_data(self) -> bool:
        try:
            return (self.valid() and self.data == self.folder / "data"
                    and not _link(self.data) and _identity(self.data) == self._payload)
        except OSError:
            return False

    def publish(self, name: str) -> Path:
        """Same-volume rename on Windows, never replace an existing release."""
        if not self.owns_data() or not safe_tree(self.data):
            raise WorkError("Cannot publish an unrecognized working directory")
        completed = self.workspace.root / "Completed"
        completed.mkdir(exist_ok=True)
        _check_path(completed)
        target = unique_target(completed, name)
        self.data.rename(target)
        return target

    def close(self, *, discard=False) -> None:
        """A missing marker, an unknown directory or any unclaimed data wins over cleanup."""
        if not self.valid():
            return
        try:
            if os.path.lexists(self.data):
                if not self.owns_data() or (not discard and any(self.data.iterdir())):
                    return
            if any(f.name not in (JOB_MARK, "data") for f in self.folder.iterdir()):
                return
            if safe_tree(self.folder):
                _stamp(self.folder, ".discard", "discard")
                self.workspace.reclaim()
        except OSError:
            logger.warning("Working files preserved after cleanup failed")
