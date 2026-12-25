"""The external tools this program starts (7z, par2) belong to it.

* Every tool process is placed in one Windows job object created with
  KILL_ON_JOB_CLOSE: when this program ends, however it ends, Windows ends
  them too. Before this, closing the window during an extraction left 7z.exe
  running on its own, with nothing to tidy up after it.
* ``kill_all`` stops exactly the tools this program started. The Stop button
  used to run ``taskkill /IM 7z.exe``: every 7-Zip of the machine, including
  one the user was running for something else.

Nothing here raises: failing to adopt a process must never fail the work it
was started for.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from typing import List, Optional

_IS_WINDOWS = os.name == "nt"
_lock = threading.Lock()
_job = None                     # job handle, kept open for the life of the process
_job_failed = False
_procs: List[subprocess.Popen] = []

_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JobObjectExtendedLimitInformation = 9

if _IS_WINDOWS:
    from ctypes import wintypes

    class _BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in
                    ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                     "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BASIC), ("IoInfo", _IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _get_job():
    """The job handle (created on first use), or None when unavailable."""
    global _job, _job_failed
    if _job is not None or _job_failed or not _IS_WINDOWS:
        return _job
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                ctypes.c_void_p, wintypes.DWORD]
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
        info = _EXTENDED()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(handle, _JobObjectExtendedLimitInformation,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
        _job = handle
    except Exception:
        _job_failed = True
    return _job


def adopt(proc: subprocess.Popen) -> bool:
    """Tie ``proc`` to this program's life and remember it for ``kill_all``.
    Returns True when Windows will end it with this program."""
    tied = False
    try:
        with _lock:
            _procs[:] = [p for p in _procs if p.poll() is None]
            _procs.append(proc)
            job = _get_job()
        if job is not None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            tied = bool(k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))))
    except Exception:
        tied = False
    return tied


def running() -> List[subprocess.Popen]:
    """The adopted processes that are still alive."""
    with _lock:
        _procs[:] = [p for p in _procs if p.poll() is None]
        return list(_procs)


def kill_all() -> int:
    """End every tool this program started and that is still running.
    Returns how many were ended."""
    n = 0
    for p in running():
        try:
            p.kill()
            n += 1
        except Exception:
            pass
    return n


def run(cmd, timeout: Optional[float] = None, capture_output: bool = False,
        **kwargs) -> subprocess.CompletedProcess:
    """``subprocess.run`` for a tool: same arguments and result, and the
    process is adopted while it runs."""
    if capture_output:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    with subprocess.Popen(cmd, **kwargs) as proc:
        adopt(proc)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        except BaseException:
            proc.kill()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
