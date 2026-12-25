"""
Turbo yEnc Decoder - Native C++ / Numba JIT Accelerated
=======================================================

Ultra-fast yEnc decoding with multiple backends:
1. Native C++ module (fastest, releases GIL) - NO NUMPY REQUIRED
2. Numba JIT compilation (fast, pure Python)
3. NumPy fallback (slowest but always works)

Key optimizations:
- C++ with GIL release for true parallelism
- Numba JIT compilation with parallel=True
- Pre-computed lookup tables
- Vectorized operations with NumPy
- Zero-copy buffer operations where possible
"""

import zlib
from typing import Tuple, Optional
from dataclasses import dataclass

# NumPy is optional - only needed for the Numba/fallback backends. It is
# imported BELOW, and only when the native decoder is unavailable: every spawned
# download worker imports this module, and numpy costs ~150 ms per spawn (and
# 27 MB of the frozen exe) for code that never runs when the native module is
# present.
HAS_NUMPY = False
np = None

# Try native C++ module first (fastest)
NATIVE_AVAILABLE = False
_native = None

def _try_load_native():
    """Load the Windows decoder shipped alongside this package."""
    global NATIVE_AVAILABLE, _native
    from pathlib import Path
    import sys

    native_dir = str(Path(__file__).resolve().parents[1] / "native")
    if native_dir not in sys.path:
        sys.path.insert(0, native_dir)
    try:
        import yenc_turbo as native_mod
    except ImportError:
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

# Try to import numba, fall back to pure numpy if not available
NUMBA_AVAILABLE = False
if not NATIVE_AVAILABLE and HAS_NUMPY:
    try:
        from numba import jit, prange, uint8, uint32, boolean
        from numba.typed import List as NumbaList
        NUMBA_AVAILABLE = True
    except ImportError:
        # Dummy decorator
        def jit(*args, **kwargs):
            def decorator(func):
                return func
            return decorator
        prange = range
else:
    # Dummy decorator when numpy not available
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    prange = range

# Pre-compute lookup tables (only if numpy available)
YENC_DECODE_TABLE = None
YENC_ESCAPE_TABLE = None
CRC32_TABLE = None

if HAS_NUMPY:
    # Pre-compute yEnc decode table (42 offset, wrap at 256)
    YENC_DECODE_TABLE = np.array([(i - 42) & 0xFF for i in range(256)], dtype=np.uint8)

    # Escape sequences: =yXX means (XX - 64 - 42) & 0xFF
    YENC_ESCAPE_TABLE = np.array([(i - 64 - 42) & 0xFF for i in range(256)], dtype=np.uint8)

    # CRC32 lookup table (IEEE polynomial)
    CRC32_TABLE = np.zeros(256, dtype=np.uint32)
    for i in range(256):
        crc = np.uint32(i)
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ np.uint32(0xEDB88320)
            else:
                crc >>= 1
        CRC32_TABLE[i] = crc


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


if NUMBA_AVAILABLE:
    @jit(nopython=True, fastmath=True, cache=True)
    def _decode_yenc_numba(src: "np.ndarray", decode_table: "np.ndarray",
                           escape_table: "np.ndarray") -> "Tuple[np.ndarray, int]":
        """
        Numba-accelerated yEnc decoding core.

        Returns decoded data and actual length.
        """
        src_len = len(src)
        # Allocate output buffer (max same size as input)
        out = np.empty(src_len, dtype=np.uint8)

        out_idx = 0
        i = 0

        while i < src_len:
            byte = src[i]

            if byte == 61:  # '=' escape character
                i += 1
                if i < src_len:
                    out[out_idx] = escape_table[src[i]]
                    out_idx += 1
            elif byte != 13 and byte != 10:  # Skip CR/LF
                out[out_idx] = decode_table[byte]
                out_idx += 1

            i += 1

        return out, out_idx

    @jit(nopython=True, fastmath=True, cache=True)
    def _crc32_numba(data: "np.ndarray", length: int, table: "np.ndarray") -> "np.uint32":
        """
        Numba-accelerated CRC32 calculation.
        """
        crc = np.uint32(0xFFFFFFFF)

        for i in range(length):
            crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8)

        return crc ^ np.uint32(0xFFFFFFFF)

    @jit(nopython=True, parallel=True, fastmath=True, cache=True)
    def _decode_batch_numba(segments: list, decode_table: "np.ndarray",
                            escape_table: "np.ndarray") -> list:
        """
        Decode multiple segments in parallel using Numba.
        """
        results = []
        n = len(segments)

        for i in prange(n):
            src = segments[i]
            decoded, length = _decode_yenc_numba(src, decode_table, escape_table)
            results.append((decoded[:length], length))

        return results

else:
    # Fallback pure NumPy implementation (vectorized, spec-correct escapes)
    def _decode_yenc_numba(src: "np.ndarray", decode_table: "np.ndarray",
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

    def _crc32_numba(data: "np.ndarray", length: int, table: "np.ndarray") -> "np.uint32":
        """NumPy fallback for CRC32."""
        import zlib
        return zlib.crc32(data[:length].tobytes()) & 0xFFFFFFFF


class TurboYEncDecoder:
    """
    High-performance yEnc decoder using Numba JIT.

    Usage:
        decoder = TurboYEncDecoder()
        result = decoder.decode(raw_data)
        if result.valid:
            write_file(result.data)
    """

    def __init__(self):
        self.decode_table = YENC_DECODE_TABLE
        self.escape_table = YENC_ESCAPE_TABLE
        self.crc_table = CRC32_TABLE

        # Warm up JIT compilation (only if numpy available)
        if NUMBA_AVAILABLE and HAS_NUMPY:
            dummy = np.array([65, 66, 67], dtype=np.uint8)
            _decode_yenc_numba(dummy, self.decode_table, self.escape_table)
            _crc32_numba(dummy, 3, self.crc_table)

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
                # Fallback to Numba/NumPy
                src_array = np.frombuffer(encoded_data, dtype=np.uint8)
                decoded_array, decoded_len = _decode_yenc_numba(
                    src_array, self.decode_table, self.escape_table
                )
                actual_crc = _crc32_numba(decoded_array, decoded_len, self.crc_table)
                decoded_bytes = bytes(decoded_array[:decoded_len])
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
                decoded_array, decoded_len = _decode_yenc_numba(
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


# Global decoder instance (reuse for JIT cache benefits)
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
