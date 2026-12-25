"""What Windows decides around the window: display scaling and the title bar.

Everything here is optional polish: each function reports whether it worked
and never raises, so the interface behaves the same (at 100 %, with a light
title bar) on a system where a call is missing.
"""
from __future__ import annotations

import ctypes
import math
import sys

BASE_DPI = 96.0


def declare_dpi_aware() -> bool:
    """Tell Windows this process draws at the real resolution of the screen,
    so that it stops stretching a 100 % bitmap (blurry at 125 % and 150 %).
    Must run before the first window exists. "System aware": one scale for
    the whole session, which is all Tk 8.6 can follow."""
    if sys.platform != "win32":
        return False
    try:
        return ctypes.windll.shcore.SetProcessDpiAwareness(1) == 0
    except Exception:
        try:
            return bool(ctypes.windll.user32.SetProcessDPIAware())
        except Exception:
            return False


def ui_scale(widget, min_height: int = 640, margin: int = 90) -> float:
    """Scale factor of the interface: 1.0 at 100 %, 1.25 at 125 % ... in steps
    of 25 %, reduced when the smallest window (``min_height`` logical pixels)
    would not fit the screen."""
    try:
        scale = float(widget.winfo_fpixels("1i")) / BASE_DPI
        screen_h = float(widget.winfo_screenheight())
    except Exception:
        return 1.0
    if not math.isfinite(scale) or not math.isfinite(screen_h):
        return 1.0
    scale = round(min(3.0, max(1.0, scale)) * 4) / 4
    while scale > 1.0 and min_height * scale > screen_h - margin:
        scale -= 0.25
    return scale


def dark_titlebar(window, dark: bool) -> bool:
    """Title bar in the dark or light colours of Windows, to match the theme.

    Only once the window is on screen: before that Tk has not created the
    frame that carries the title bar, and the call would land on nothing.
    Returns False then, so the caller simply tries again later."""
    if sys.platform != "win32":
        return False
    try:
        window.update_idletasks()
        if not window.winfo_viewable():
            return False
        hwnd = int(window.wm_frame(), 16)
        if not hwnd:
            return False
        dwm = ctypes.windll.dwmapi
        value = ctypes.c_int(1 if dark else 0)
        for attribute in (20, 19):                   # DWMWA_USE_IMMERSIVE_DARK_MODE (19 before Windows 10 20H1)
            if dwm.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), ctypes.c_uint(attribute),
                                         ctypes.byref(value), ctypes.sizeof(value)) == 0:
                return True
    except Exception:
        pass
    return False
