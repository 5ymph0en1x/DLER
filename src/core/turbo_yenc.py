"""Native AVX2 yEnc decoder with a lazy NumPy fallback."""

import zlib
from typing import Tuple, Optional
from dataclasses import dataclass

# Load NumPy only in a worker for which the extension is unavailable.
HAS_NUMPY = False
np = None

# Try native C++ module first (fastest)
NATIVE_AVAILABLE = False
NATIVE_ERROR = ""       # why the native decoder is not in use ("" when it is)
_native = None
_ISA_TAG = b"YENC_TURBO_ISA="


def native_isa(native_dir) -> str:
    """Instruction set the decoder in ``native_dir`` was built for ("avx2" or
    "scalar"), "" when unknown. Read from the file, never asked of the module:
    an AVX2 build may execute AVX2 instructions as soon as it is loaded."""
    import importlib.machinery
    try:
        spec = importlib.machinery.PathFinder.find_spec("yenc_turbo", [str(native_dir)])
        if spec is None or not spec.origin:
            return ""
        with open(spec.origin, "rb") as f:
            data = f.read()
    except (OSError, ValueError, ImportError):
        return ""
    at = data.find(_ISA_TAG)
    if at < 0:
        return ""
    return data[at + len(_ISA_TAG):data.find(b"\0", at)].decode("ascii", "replace")


def _cpu_has_avx2() -> bool:
    """AVX2 supported by the processor AND enabled by Windows."""
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
    except (AttributeError, OSError):
        return True     # not Windows: the import itself decides


def _try_load_native():
    """Load the Windows decoder shipped alongside this package."""
    global NATIVE_AVAILABLE, NATIVE_ERROR, _native
    from pathlib import Path
    import sys

    native_dir = str(Path(__file__).resolve().parents[1] / "native")
    if native_dir not in sys.path:
        sys.path.insert(0, native_dir)
    if native_isa(native_dir) == "avx2" and not _cpu_has_avx2():
        NATIVE_ERROR = ("This build of DLER needs a processor with AVX2, enabled by Windows. "
                        "Use the build made for processors without AVX2.")
        return False
    try:
        import yenc_turbo as native_mod
    except ImportError as exc:
        NATIVE_ERROR = f"The native yEnc decoder could not be loaded ({exc})."
        return False
    _native = native_mod
    NATIVE_AVAILABLE = True
    return True


_try_load_native()

if not NATIVE_AVAILABLE:
    try:
        import numpy as np
        HAS_NUMPY = True
    except ImportError:
        pass

# Pre-compute lookup tables (only if numpy available)
YENC_DECODE_TABLE = None
YENC_ESCAPE_TABLE = None

if HAS_NUMPY:
    # Pre-compute yEnc decode table (42 offset, wrap at 256)
    YENC_DECODE_TABLE = np.array([(i - 42) & 0xFF for i in range(256)], dtype=np.uint8)

    # Escape sequences: =yXX means (XX - 64 - 42) & 0xFF
    YENC_ESCAPE_TABLE = np.array([(i - 64 - 42) & 0xFF for i in range(256)], dtype=np.uint8)


@dataclass
class YEncResult:
    """Result of yEnc decoding."""
    data: bytes
    filename: str
    size: int
    part: int
    begin: int
    end: int
    crc32: int
    valid: bool
    # True only when the trailer carried a CRC and it was compared. An article
    # with no CRC is still `valid` (usable), but nothing vouched for its bytes.
    crc_checked: bool = False


def _decode_yenc_numpy(src: "np.ndarray", decode_table: "np.ndarray",
                       escape_table: "np.ndarray") -> "Tuple[np.ndarray, int]":
    """NumPy fallback for yEnc decoding.

    CR/LF are dropped first (escape pairs never span a line break in valid
    yEnc), then the byte following each '=' is decoded via the escape table
    and the '=' markers themselves are removed.
    """
    data = src[(src != 13) & (src != 10)]
    n = len(data)
    if n == 0:
        return data.copy(), 0
    out = decode_table[data]
    esc_idx = np.flatnonzero(data == 61)
    if len(esc_idx) == 0:
        return out, n
    # True escape starters only: an '=' immediately following a starter is
    # that starter's escaped byte, not a new escape (never occurs in valid
    # yEnc, but stay correct on malformed input).
    starters = []
    prev_starter = -2
    for i in esc_idx:
        if i == prev_starter + 1:
            continue
        starters.append(i)
        prev_starter = i
    starters_arr = np.asarray(starters, dtype=np.int64)
    targets = starters_arr + 1
    targets = targets[targets < n]
    out[targets] = escape_table[data[targets]]
    keep = np.ones(n, dtype=np.bool_)
    keep[starters_arr] = False
    out = out[keep]
    return out, len(out)

class TurboYEncDecoder:
    """
    Decode article payloads and validate their CRC.

    Usage:
        decoder = TurboYEncDecoder()
        result = decoder.decode(raw_data)
        if result.valid:
            write_file(result.data)
    """

    def __init__(self):
        self.decode_table = YENC_DECODE_TABLE
        self.escape_table = YENC_ESCAPE_TABLE

    def decode(self, raw_data: bytes) -> Optional[YEncResult]:
        """
        Decode yEnc encoded data.

        Args:
            raw_data: Raw yEnc encoded bytes (article body)

        Returns:
            YEncResult with decoded data and metadata, or None if invalid
        """
        try:
            # Parse header (obfuscated names can push the =ybegin line well
            # past 200 bytes — cap generously, not tightly)
            header_end = raw_data.find(b'\r\n', 0, 4096)
            if header_end == -1:
                return None

            header = raw_data[:header_end].decode('latin-1')
            if not header.startswith('=ybegin'):
                return None

            # Extract metadata from header
            filename = self._extract_param(header, 'name')
            size = int(self._extract_param(header, 'size') or 0)
            line_size = int(self._extract_param(header, 'line') or 128)
            part = int(self._extract_param(header, 'part') or 1)

            # Check for =ypart header (multipart)
            begin = 1
            end = size
            data_start = header_end + 2

            if b'=ypart' in raw_data[header_end:header_end + 100]:
                part_header_end = raw_data.find(b'\r\n', header_end + 2, header_end + 1024)
                if part_header_end != -1:
                    part_header = raw_data[header_end + 2:part_header_end].decode('latin-1')
                    begin = int(self._extract_param(part_header, 'begin') or 1)
                    end = int(self._extract_param(part_header, 'end') or size)
                    data_start = part_header_end + 2

            # Find =yend trailer
            trailer_start = raw_data.rfind(b'=yend')
            if trailer_start == -1:
                data_end = len(raw_data)
                expected_crc = 0
            else:
                data_end = raw_data.rfind(b'\r\n', 0, trailer_start)
                if data_end == -1:
                    data_end = trailer_start

                trailer = raw_data[trailer_start:].decode('latin-1', errors='ignore')
                # pcrc32 is THIS part's CRC — always prefer it over the
                # whole-file crc32 (we only hash this article's bytes; on the
                # final part of a multipart post both are present and using
                # crc32 would flag a false mismatch).
                crc_str = self._extract_param(trailer, 'pcrc32') or self._extract_param(trailer, 'crc32')
                expected_crc = int(crc_str, 16) if crc_str else 0

            # Encoded payload as a VIEW (a bytes slice here would copy the whole
            # ~740 KB article once more for nothing).
            encoded_data = memoryview(raw_data)[data_start:data_end]

            # Use native C++ module if available (FASTEST - releases GIL)
            if NATIVE_AVAILABLE:
                decoded_bytes = _native.decode(encoded_data)
                # zlib's CRC32 (hardware carry-less multiply, ~10 GB/s, GIL
                # released) is ~3.5x faster than the module's slice-by-16.
                actual_crc = zlib.crc32(decoded_bytes)
            elif HAS_NUMPY:
                # Fallback to NumPy
                src_array = np.frombuffer(encoded_data, dtype=np.uint8)
                decoded_array, decoded_len = _decode_yenc_numpy(
                    src_array, self.decode_table, self.escape_table
                )
                decoded_bytes = bytes(decoded_array[:decoded_len])
                actual_crc = zlib.crc32(decoded_bytes)
            else:
                # No decoder available
                return None

            # Validate CRC
            valid = (expected_crc == 0) or (actual_crc == expected_crc)

            return YEncResult(
                data=decoded_bytes,
                filename=filename or "",
                size=size,
                part=part,
                begin=begin,
                end=end,
                crc32=actual_crc,
                valid=valid,
                crc_checked=(expected_crc != 0),
            )

        except Exception as e:
            return None

    def decode_body_only(self, body_data: bytes) -> Optional[bytes]:
        """
        Fast decode of body data only, skipping header parsing.
        Use when you don't need metadata.
        """
        try:
            # Use native C++ module if available (FASTEST - releases GIL)
            if NATIVE_AVAILABLE:
                return _native.decode(body_data)
            elif HAS_NUMPY:
                src_array = np.frombuffer(body_data, dtype=np.uint8)
                decoded_array, decoded_len = _decode_yenc_numpy(
                    src_array, self.decode_table, self.escape_table
                )
                return bytes(decoded_array[:decoded_len])
            else:
                return None
        except:
            return None

    @staticmethod
    def _extract_param(header: str, param: str) -> Optional[str]:
        """Extract parameter value from yEnc header.

        Matches only at a token boundary so 'crc32=' never matches inside
        'pcrc32=' (and 'name=' never inside 'filename=').
        """
        search = f'{param}='
        idx = header.find(search)
        while idx > 0 and header[idx - 1] not in ' \t':
            idx = header.find(search, idx + 1)
        if idx == -1:
            return None

        start = idx + len(search)
        # name= can contain spaces and is defined to be the last parameter
        if param == 'name':
            return header[start:].strip()

        end = header.find(' ', start)
        if end == -1:
            end = len(header)
        return header[start:end].strip()


# Global decoder instance
_decoder = None

def get_decoder() -> TurboYEncDecoder:
    """Get shared decoder instance."""
    global _decoder
    if _decoder is None:
        _decoder = TurboYEncDecoder()
    return _decoder


def decode_yenc_fast(raw_data: bytes) -> Optional[YEncResult]:
    """Convenience function for fast yEnc decoding."""
    return get_decoder().decode(raw_data)
