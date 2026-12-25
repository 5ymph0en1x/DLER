"""ArchiveProbe — early "is this archive streamable?" decision from header bytes.

Task 3 of flux-tendu streaming extraction Plan 1.

Plan-1 streamable rule (binding):
  streamable=True  iff  fmt in {"rar4","rar5"}
                   AND  every file's method is stored (0x30 for RAR4, 0 for RAR5)
                   AND  not encrypted_headers
                   AND  not encrypted_data

ZIP, 7z, compressed, encrypted → streamable=False with a precise reason.

Plan 2 will relax the encrypted_data case when a password is supplied.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.core.ram_rar import parse_rar_volume_info, RarFileEntry

# Archive magic bytes
RAR4_SIG = b"Rar!\x1a\x07\x00"
RAR5_SIG = b"Rar!\x1a\x07\x01\x00"
ZIP_SIGS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
SEVENZ_SIG = b"7z\xbc\xaf\x27\x1c"

# Stored method constants
_RAR4_STORED = 0x30
_RAR5_STORED = 0


@dataclass
class ProbeResult:
    """Result of probing the first bytes of an archive.

    Fields
    ------
    fmt             : 'rar4' | 'rar5' | 'zip' | '7z' | 'unknown'
    streamable      : True only for plain stored RAR4/RAR5 (Plan-1 rule)
    reason          : human-readable explanation (always set)
    files           : list of RarFileEntry parsed from the first volume header
    needs_password  : True when a password would be required to continue
    encrypted_data  : True when file data is encrypted
    encrypted_headers: True when archive headers are encrypted (e.g. RAR5 -hp)
    """
    fmt: str
    streamable: bool
    reason: str
    files: list = field(default_factory=list)
    needs_password: bool = False
    encrypted_data: bool = False
    encrypted_headers: bool = False


class ArchiveProbe:
    """Pure header analysis — no I/O, no side effects."""

    @staticmethod
    def probe(head_bytes: bytes, password: str | None = None) -> ProbeResult:
        """Probe the first bytes of an archive and return a ProbeResult.

        Parameters
        ----------
        head_bytes : bytes
            The leading bytes of the first volume (64 KB is enough).
        password : str | None
            Reserved for Plan 2 (encrypted-data streaming with a password).
            In Plan 1, any encrypted-data archive is still routed to fallback
            regardless of whether a password is supplied.
        """
        b = head_bytes

        # --- Identify format from magic ---
        if b[:8] == RAR5_SIG:
            fmt = "rar5"
            stored_method = _RAR5_STORED
        elif b[:7] == RAR4_SIG:
            fmt = "rar4"
            stored_method = _RAR4_STORED
        elif len(b) >= 4 and b[:4] in ZIP_SIGS:
            return ProbeResult("zip", False, "ZIP demux is Plan 2")
        elif len(b) >= 6 and b[:6] == SEVENZ_SIG:
            return ProbeResult("7z", False, "7z is compressed (LZMA)")
        else:
            return ProbeResult("unknown", False, "unrecognized magic bytes")

        # --- Parse the RAR header ---
        try:
            info = parse_rar_volume_info(b)
        except Exception as exc:
            return ProbeResult(fmt, False, f"header parse failed: {exc}")

        # --- Whole-archive header encryption (RAR4 MHD_PASSWORD / RAR5 -hp) ---
        if getattr(info, "is_encrypted", False):
            return ProbeResult(
                fmt, False,
                "encrypted headers (cannot read structure without password)",
                needs_password=True,
                encrypted_headers=True,
            )

        files: list[RarFileEntry] = info.files

        if not files:
            return ProbeResult(fmt, False, "no file header found in first volume")

        # --- Check for encrypted data (LHD_PASSWORD / RAR5 enc record) ---
        if any(f.encrypted for f in files):
            return ProbeResult(
                fmt, False,
                "encrypted data (Plan 2 with password)",
                files=files,
                encrypted_data=True,
                needs_password=True,
            )

        # --- Check every file is stored ---
        if any(f.method != stored_method for f in files):
            bad_methods = {f.method for f in files if f.method != stored_method}
            return ProbeResult(
                fmt, False,
                f"compressed (method {bad_methods} != store {stored_method:#x})",
                files=files,
            )

        # --- All good: streamable ---
        return ProbeResult(
            fmt, True,
            "stored RAR, headers readable",
            files=files,
        )
