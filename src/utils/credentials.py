"""Protect config secrets with current-user Windows DPAPI. No plaintext fallback."""
import base64
import ctypes as ct
from ctypes import wintypes as wt

from ctypes import POINTER, byref

_PREFIX = "dpapi:v1:"
_UI_FORBIDDEN = 1


class CredentialError(RuntimeError):
    """No DPAPI error should expose a secret or trigger a configuration reset."""


class Blob(ct.Structure):
    _fields_ = [("cbData", wt.DWORD), ("pbData", ct.c_void_p)]


def _dpapi(data: bytes, decrypt: bool) -> bytes:
    crypt = ct.WinDLL("crypt32", use_last_error=True)
    free = ct.WinDLL("kernel32", use_last_error=True).LocalFree
    free.argtypes, free.restype = [ct.c_void_p], ct.c_void_p
    api = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    api.argtypes = [POINTER(Blob), ct.c_void_p, POINTER(Blob), ct.c_void_p,
                    ct.c_void_p, wt.DWORD, POINTER(Blob)]
    api.restype = wt.BOOL
    buf = ct.create_string_buffer(data)
    source = Blob(len(data), ct.addressof(buf))
    result = Blob()
    try:
        if not api(byref(source), None, None, None, None, _UI_FORBIDDEN, byref(result)):
            raise CredentialError("Windows could not access the credentials for this user profile.")
        return ct.string_at(result.pbData, result.cbData)
    finally:
        ct.memset(buf, 0, len(buf))
        if result.pbData:
            ct.memset(result.pbData, 0, result.cbData)
            free(result.pbData)


def protect(value: str) -> str:
    if not value:
        return ""
    return _PREFIX + base64.b64encode(_dpapi(value.encode("utf-8"), False)).decode("ascii")


def unprotect(value: str) -> str:
    if not value:
        return ""
    if not isinstance(value, str) or not value.startswith(_PREFIX):
        raise CredentialError("Invalid protected credential. Configuration left unchanged.")
    try:
        return _dpapi(base64.b64decode(value[len(_PREFIX):], validate=True), True).decode("utf-8")
    except (ValueError, UnicodeError) as exc:
        raise CredentialError("Cannot read protected credential. Configuration left unchanged.") from exc
