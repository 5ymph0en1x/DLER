"""Why a release failed, as a short code the interface can explain.

The codes are plain strings shared with ``src/gui/model.py`` (which turns each
into a sentence); this module must not import the interface. An empty code
means "not classified": the interface then shows the raw message untouched.
"""
from __future__ import annotations

PAR2_UNREPAIRABLE = "par2_unrepairable"
PASSWORD = "password"
DISK_FULL = "disk_full"
SERVER = "server"
EXTRACT_FAILED = "extract_failed"
STOPPED = "stopped"

# What extraction tools and Windows say when the disk is full (lower case).
_DISK_FULL_MARKS = (
    "not enough space", "no space left", "disk full", "disk is full",
    "espace insuffisant", "winerror 112", "errno 28",
)


def is_disk_full(exc) -> bool:
    """True for the OSError a full disk produces (errno 28, or Windows 112)."""
    if not isinstance(exc, OSError):
        return False
    return exc.errno == 28 or getattr(exc, "winerror", None) in (112, 39)


def classify_extract_failure(message) -> str:
    """Reason code of a failed extraction, from what the tool reported."""
    text = str(message or "").lower()
    if "password" in text:
        return PASSWORD
    if any(mark in text for mark in _DISK_FULL_MARKS):
        return DISK_FULL
    return EXTRACT_FAILED


def classify_download_failure(bytes_received, connect_failed) -> str:
    """Reason code of a download that returned without success.

    SERVER only on positive evidence: the engine reported that it could not
    open a single connection (unreachable server, refused credentials, blocked
    account) AND nothing was received. "Nothing received" alone proves
    nothing: a release whose articles are all gone, or a file that is not an
    NZB, look the same. Anything else is "" and the repair step judges."""
    try:
        return SERVER if bool(connect_failed) and int(bytes_received or 0) <= 0 else ""
    except (TypeError, ValueError):
        return ""


def disk_of(path) -> str:
    """Return the drive letter with its colon, or an empty string."""
    if not path:
        return ""
    text = str(path)
    return text[:2].upper() if len(text) >= 2 and text[1] == ":" and text[0].isalpha() else ""
