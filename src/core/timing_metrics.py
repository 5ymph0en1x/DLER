"""Pure helpers turning raw byte/second measurements into the throughput
metrics shown on the recap card. No I/O, no engine deps — unit-testable."""
from __future__ import annotations


def mbps(bytes_: int, seconds: float) -> float:
    """Base-10 MB/s, or 0.0 when the inputs are missing/invalid."""
    if seconds and seconds > 0 and bytes_ and bytes_ > 0:
        return round(bytes_ / 1e6 / seconds, 1)
    return 0.0


def build_timing(download_bytes: int, download_write_s: float,
                 final_kind: str | None, final_bytes: int, final_s: float,
                 total_s: float) -> dict:
    """Assemble the timing metrics for the post-script context dict."""
    return {
        "dl_mbps": mbps(download_bytes, download_write_s),
        "dl_s": round(download_write_s or 0, 1),
        "final_kind": final_kind or "",
        "final_mbps": mbps(final_bytes, final_s),
        "final_s": round(final_s or 0, 1),
        "final_bytes": int(final_bytes or 0),
        "total_s": round(total_s or 0, 1),
    }
