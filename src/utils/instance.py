"""One UI per Windows profile. Spawned workers exit through freeze_support first."""
import ctypes as ct
from ctypes import wintypes as w
from hashlib import sha256
import os
from pathlib import Path

_win = ct.WinDLL("kernel32", use_last_error=True)
_mutex = _win.CreateMutexW
_mutex.argtypes = [ct.c_void_p, w.BOOL, w.LPCWSTR]
_mutex.restype = w.HANDLE
_event = _win.CreateEventW
_event.argtypes = [ct.c_void_p, w.BOOL, w.BOOL, w.LPCWSTR]
_event.restype = w.HANDLE
_win.CloseHandle.argtypes = [w.HANDLE]
_win.SetEvent.argtypes = [w.HANDLE]
_win.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
_win.WaitForSingleObject.restype = w.DWORD


class Instance:
    def __init__(self, profile=None):
        path = os.path.normcase(str(Path(profile or Path.home()).resolve()))
        self.name = "Global\\DLER-" + sha256(path.encode("utf-8")).hexdigest()
        self.mutex = self.event = None

    def __enter__(self):
        # Create the wakeup channel first, including during simultaneous launches.
        self.event = _event(None, False, False, self.name + "-show")
        if not self.event:
            raise ct.WinError(ct.get_last_error())
        ct.set_last_error(0)
        self.mutex = _mutex(None, False, self.name)
        error = ct.get_last_error()
        if not self.mutex:
            self.close()
            raise ct.WinError(error)
        self.primary = error != 183  # ERROR_ALREADY_EXISTS
        if not self.primary:
            _win.SetEvent(self.event)
        return self

    def check(self, app):
        if not self.event:
            return
        if _win.WaitForSingleObject(self.event, 0) == 0:
            app._show_window()
        app._master.after(350, self.check, app)

    def close(self):
        for handle in (self.mutex, self.event):
            if handle:
                _win.CloseHandle(handle)
        self.mutex = self.event = None

    def __exit__(self, *exc):
        self.close()
