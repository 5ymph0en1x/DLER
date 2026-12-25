"""Colour tokens of the two themes, and which theme to show.

No Tk, no Pillow: the view asks this module for colours by ROLE, never by
value, so both themes stay complete and the contrast rule (every text at
least 4.5:1 on its ground) is checked by a test on this table.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

ROLES: Tuple[str, ...] = (
    "bg", "surface", "inset", "line", "text", "text2", "text3",
    "accent", "accent_soft", "on_accent", "blue", "amber", "red",
)

THEMES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg": "#101214", "surface": "#181B1F", "inset": "#1F2328", "line": "#2A2F36",
        "text": "#ECEEF1", "text2": "#A3AAB5", "text3": "#8B93A0",
        "accent": "#4CC38A", "accent_soft": "#2E7D5B", "on_accent": "#0B1F15",
        "blue": "#7FA8E8", "amber": "#E3B341", "red": "#F97066",
    },
    "light": {
        "bg": "#F4F5F7", "surface": "#FFFFFF", "inset": "#F4F5F7", "line": "#E1E4E9",
        "text": "#15181D", "text2": "#515865", "text3": "#626A78",
        "accent": "#1B7F4F", "accent_soft": "#6FB08F", "on_accent": "#FFFFFF",
        "blue": "#2F5FA8", "amber": "#8A5A00", "red": "#B42318",
    },
}

# Every (text role, ground role) the interface is allowed to combine.
TEXT_PAIRS: Tuple[Tuple[str, str], ...] = tuple(
    [(fg, bg) for fg in ("text", "text2", "text3", "accent", "red")
     for bg in ("bg", "surface", "inset")]
    + [("on_accent", "accent")]
    + [(fg, bg) for fg in ("blue", "amber") for bg in ("surface", "inset")]
)

_SETTINGS = ("auto", "light", "dark")


def _luminance(color: str) -> float:
    c = color.lstrip("#")
    out = []
    for i in (0, 2, 4):
        v = int(c[i:i + 2], 16) / 255.0
        out.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2]


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2 contrast ratio of two ``#RRGGBB`` colours (1.0 .. 21.0)."""
    a, b = _luminance(fg), _luminance(bg)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _read_apps_use_light_theme() -> int:
    import winreg
    key = winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                         r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
    try:
        value, _kind = winreg.QueryValueEx(key, "AppsUseLightTheme")
    finally:
        winreg.CloseKey(key)
    return int(value)


def windows_prefers_dark(read_value: Optional[Callable[[], int]] = None) -> bool:
    """True when Windows' "app mode" is dark. Unknown (other system, missing
    key, any error) counts as dark: the look DLER has always had."""
    try:
        return int((read_value or _read_apps_use_light_theme)()) == 0
    except Exception:
        return True


def theme_setting(ui) -> str:
    """The user's choice: "auto" | "light" | "dark".

    ``ui.theme`` when it holds one of those; otherwise the older boolean
    ``ui.dark_mode`` decides (config files written before the theme key)."""
    value = getattr(ui, "theme", "")
    if value in _SETTINGS:
        return value
    return "dark" if getattr(ui, "dark_mode", True) else "light"


def resolve_theme(setting: str, system_dark: bool) -> str:
    """The theme to draw: "light" | "dark"."""
    if setting in ("light", "dark"):
        return setting
    if setting == "auto":
        return "dark" if system_dark else "light"
    return "dark"
