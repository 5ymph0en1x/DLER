"""What the interface shows, as plain data and pure functions.

The orchestration fills a ``ReleaseState``; the view displays what the
functions of this module return. No Tk, no engine import: every sentence the
user reads about a transfer is produced, and tested, here.

Real transfers are messy: announced sizes are approximate (more can arrive
than announced), reception stalls, counters step back. Nothing here raises on
such data, and nothing is announced that the data does not support — a time
left is only given when a real rate backs it.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .i18n import NBSP, Translator, round_eta

# stage kinds
RECEIVE, VERIFY, EXTRACT, MOVE = "receive", "verify", "extract", "move"
# stage statuses
PENDING, ACTIVE, DONE, SKIPPED, FAILED = "pending", "active", "done", "skipped", "failed"
# what the verification is doing
PAR2_INLINE = "inline"              # during reception: per-article checks
PAR2_NOT_NEEDED = "not_needed"      # transfer proved the data intact
PAR2_VERIFYING = "verifying"
PAR2_REPAIRING = "repairing"
PAR2_VERIFIED = "verified"          # a full PAR2 pass ran and found nothing to repair
PAR2_REPAIRED = "repaired"
PAR2_IMPOSSIBLE = "impossible"

MIN_RATE = 1024.0                   # bytes/s below which a rate backs no estimate
MAX_ETA = 99 * 3600                 # seconds beyond which a time left is not worth saying


def _rate_ok(rate) -> bool:
    return isinstance(rate, (int, float)) and math.isfinite(rate) and rate >= MIN_RATE


@dataclass
class StageState:
    kind: str
    status: str = PENDING
    done_bytes: int = 0
    total_bytes: int = 0
    rate: float = 0.0                       # bytes/s, smoothed
    percent: Optional[float] = None         # 0..100 when only a percentage is known (7z)
    note_key: str = ""                      # i18n key of a short note, e.g. "tile.moving"
    note_args: Dict[str, object] = field(default_factory=dict)
    started_at: float = 0.0
    ended_at: float = 0.0

    @property
    def fraction(self) -> float:
        """Progress in 0..1; never more than 1 (announced sizes are approximate)."""
        if self.percent is not None:
            value = self.percent / 100.0
        elif self.total_bytes > 0:
            value = self.done_bytes / self.total_bytes
        else:
            return 0.0
        return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0

    @property
    def duration(self) -> float:
        if self.started_at <= 0 or self.ended_at <= 0:
            return 0.0
        return max(0.0, self.ended_at - self.started_at)


@dataclass
class Health:
    articles_done: int = 0
    articles_total: int = 0
    missing: int = 0
    connections: int = 0
    connections_max: int = 0
    raw_queue: int = 0
    raw_queue_cap: int = 0
    write_queue: int = 0
    write_queue_cap: int = 0
    ram_used: int = 0
    ram_budget: int = 0
    scratch_free: int = -1                  # -1 = unknown
    dest_free: int = -1
    scratch_disk: str = ""                  # e.g. "C:"
    dest_disk: str = ""


@dataclass
class ReleaseState:
    raw_name: str
    queue_pos: int = 1
    queue_len: int = 1
    receive: StageState = field(default_factory=lambda: StageState(RECEIVE))
    verify: StageState = field(default_factory=lambda: StageState(VERIFY))
    final: StageState = field(default_factory=lambda: StageState(EXTRACT))
    health: Health = field(default_factory=Health)
    paused: bool = False
    par2_state: str = PAR2_INLINE
    par2_blocks: int = 0
    outcome: str = ""                       # "" | "done" | "repaired" | "failed" | "stopped"
    failure: Optional[Failure] = None
    files_count: int = 0
    dest_path: str = ""
    started_at: float = 0.0
    ended_at: float = 0.0
    # What sets the pace, as held steady by the feed (None: work it out now).
    pace: Optional[str] = None

    @classmethod
    def new(cls, raw_name: str, total_bytes: int, final_kind: str = EXTRACT) -> "ReleaseState":
        return cls(raw_name=raw_name,
                   receive=StageState(RECEIVE, total_bytes=max(0, int(total_bytes))),
                   verify=StageState(VERIFY),
                   final=StageState(final_kind))


class RateMeter:
    """Smoothed rate (bytes/s) from a cumulative byte counter.

    * the rate falls to exactly 0 once nothing has arrived for
      ``stall_seconds`` (an exponential average alone never reaches zero, and
      a time left computed from its tail grows without bound);
    * samples that cannot be a measurement are ignored: taken less than 50 ms
      after the previous one, or with a clock that is not a number;
    * a clock that steps back restarts the reference instead of freezing.
    """

    MIN_DT = 0.05

    def __init__(self, alpha: float = 0.2, stall_seconds: float = 3.0):
        self.alpha = alpha
        self.stall_seconds = stall_seconds
        self.rate = 0.0
        self._last_total: Optional[float] = None
        self._last_time = 0.0
        self._last_change = 0.0
        self._primed = False

    def update(self, total: int, now: float) -> float:
        try:
            total, now = float(total), float(now)
        except (TypeError, ValueError):
            return self.rate
        if not (math.isfinite(total) and math.isfinite(now)):
            return self.rate
        if self._last_total is None:
            self._last_total, self._last_time, self._last_change = total, now, now
            return 0.0
        dt = now - self._last_time
        if dt < 0:                                   # clock stepped back
            self._last_total, self._last_time, self._last_change = total, now, now
            return self.rate
        if dt < self.MIN_DT:
            return self.rate
        delta = total - self._last_total
        if delta > 0:
            self._last_change = now
        inst = max(0.0, delta) / dt
        self._last_total, self._last_time = total, now
        if not self._primed:
            self.rate, self._primed = inst, True
        else:
            self.rate = self.alpha * inst + (1.0 - self.alpha) * self.rate
        if now - self._last_change >= self.stall_seconds or self.rate < 1.0:
            self.rate, self._primed = 0.0, False     # stalled: the next real sample counts at once
        return self.rate


class Steady:
    """A label that only changes once the new value has held for ``hold``
    seconds (the first value shows at once). Keeps the "what sets the pace"
    line still when two rates are close and swap places every second."""

    def __init__(self, hold: float = 3.0):
        self.hold = hold
        self.value = ""
        self._candidate = ""
        self._since = 0.0

    def update(self, value, now) -> str:
        value = value if isinstance(value, str) else ""
        try:
            now = float(now)
        except (TypeError, ValueError):
            return self.value
        if not math.isfinite(now):
            return self.value
        if value == self.value:
            self._candidate = value
            return self.value
        if not self.value:                           # nothing shown yet: no reason to wait
            self.value = self._candidate = value
            self._since = now
            return self.value
        if value != self._candidate or now < self._since:
            self._candidate, self._since = value, now
        elif now - self._since >= self.hold:
            self.value = value
        return self.value


@dataclass(frozen=True)
class Eta:
    seconds: Optional[int]
    scope: str                              # "final" (to the destination) | "receive" | ""


_NO_ETA = Eta(None, "")


def _remaining(st: StageState, rate, total: int) -> Optional[float]:
    """Seconds left on a stage, or None when the data cannot say."""
    if not _rate_ok(rate) or total <= 0 or st.done_bytes >= total:
        return None
    return (total - st.done_bytes) / rate


def estimate(r: ReleaseState, dest_rate_hint: Optional[float] = None) -> Eta:
    """Time left until the release is in its destination folder.

    The slower of "what is left to receive" and "what is left to write to the
    destination". Before the final write has started its rate comes from
    ``dest_rate_hint`` (history); without one only the reception is announced.
    Nothing is announced when a rate is missing or negligible, when a total is
    unknown or already exceeded, or when the answer would be under a second or
    over ``MAX_ETA``."""
    recv, fin = r.receive, r.final
    if recv.status == DONE:
        rem_recv: Optional[float] = 0.0
    elif recv.status == ACTIVE:
        rem_recv = _remaining(recv, recv.rate, recv.total_bytes)
    else:
        rem_recv = None
    if rem_recv is None:
        return _NO_ETA

    if fin.status in (DONE, SKIPPED):
        rem_final: Optional[float] = 0.0
    else:
        total = fin.total_bytes or recv.total_bytes
        if fin.status == ACTIVE:
            rem_final = _remaining(fin, fin.rate, total)
        elif recv.status != DONE:
            rem_final = _remaining(fin, dest_rate_hint, total)
        else:
            rem_final = None

    if rem_final is None:
        value, scope = (rem_recv, "receive") if recv.status == ACTIVE else (None, "")
    else:
        value, scope = max(rem_recv, rem_final), "final"
    if value is None or not math.isfinite(value) or value > MAX_ETA:
        return _NO_ETA
    seconds = round_eta(value)
    return Eta(seconds, scope) if seconds >= 1 else _NO_ETA


def _fill(used: int, cap: int) -> float:
    return used / cap if cap > 0 else 0.0


def limiter(r: ReleaseState) -> str:
    """What sets the pace right now: "destination" | "scratch" | "cpu" |
    "network" | "" (nothing running, or nothing flowing)."""
    recv, fin, h = r.receive, r.final, r.health
    recv_active = recv.status == ACTIVE
    if fin.status == ACTIVE and _rate_ok(fin.rate) and (not recv_active or fin.rate < recv.rate):
        return "destination"
    if not recv_active:
        return ""
    write_fill = _fill(h.write_queue, h.write_queue_cap)
    if write_fill > 0.8:
        return "scratch"
    if _fill(h.raw_queue, h.raw_queue_cap) > 0.8 and write_fill < 0.2:
        return "cpu"
    return "network" if _rate_ok(recv.rate) else ""


# ---------------------------------------------------------------------------
# Texts shown for a release
# ---------------------------------------------------------------------------

def headline(r: ReleaseState, tr: Translator, dest_rate_hint: Optional[float] = None) -> str:
    """The one sentence that says what is happening and when it will be ready
    ("" once the release has an outcome: the end card speaks then)."""
    if r.outcome:
        return ""
    recv_active = r.receive.status == ACTIVE
    fin_active = r.final.status == ACTIVE
    if r.paused and r.receive.status != DONE:        # the pause only concerns reception
        return tr.t("headline.paused")
    if r.par2_state == PAR2_REPAIRING:
        return tr.plural("headline.repairing", r.par2_blocks)
    if r.par2_state == PAR2_VERIFYING and not fin_active:
        if r.health.missing > 0:                     # say why a full check is needed
            return tr.plural("headline.verifying_missing", r.health.missing)
        return tr.t("headline.verifying")

    eta = estimate(r, dest_rate_hint)
    ready = ""
    if eta.scope == "final" and eta.seconds is not None:
        ready = " " + tr.t("headline.ready", eta=tr.duration(eta.seconds))
    moving = r.final.kind == MOVE

    if recv_active and fin_active:
        return tr.t("headline.both_move" if moving else "headline.both_extract") + ready
    if recv_active:
        if eta.scope == "receive" and eta.seconds is not None:
            return tr.t("headline.receiving_left", eta=tr.duration(eta.seconds))
        return tr.t("headline.receiving") + ready
    if fin_active:
        return tr.t("headline.final_move" if moving else "headline.final_extract") + ready
    if r.receive.status == DONE:
        return tr.t("headline.received")
    return tr.t("headline.preparing")


def limiter_sentence(r: ReleaseState, tr: Translator) -> str:
    """What sets the pace, in words ("" when paused or when nothing flows)."""
    if r.paused or r.outcome:
        return ""
    kind = r.pace if r.pace is not None else limiter(r)
    if kind == "destination":
        key = "limiter.destination" if r.receive.status == ACTIVE else "limiter.destination_only"
        text = tr.t(key, disk=r.health.dest_disk)
    elif kind == "scratch":
        text = tr.t("limiter.scratch", disk=r.health.scratch_disk)
    elif kind == "cpu":
        text = tr.t("limiter.cpu")
    elif kind == "network":
        text = tr.t("limiter.network")
    else:
        return ""
    return text.replace(" ()", "")                   # disk label not known yet


@dataclass(frozen=True)
class TileText:
    title: str
    right: str          # top right: percentage or state
    left: str           # bottom left: "x of y" or what the stage is doing
    detail: str         # bottom right: rate or a short note


_STATUS_KEY = {PENDING: "tile.pending", SKIPPED: "tile.skipped", FAILED: "tile.failed"}
_PAR2_KEY = {PAR2_REPAIRING: "tile.par2_repairing", PAR2_REPAIRED: "tile.par2_repaired",
             PAR2_IMPOSSIBLE: "tile.par2_impossible"}
_PAR2_PLAIN = {PAR2_NOT_NEEDED: "tile.par2_not_needed", PAR2_VERIFYING: "tile.par2_verifying",
               PAR2_VERIFIED: "tile.par2_verified"}


def _note(st: StageState, tr: Translator) -> str:
    if not st.note_key:
        return ""
    try:
        return tr.t(st.note_key, **st.note_args)
    except TypeError:                                # an argument named like a parameter of t()
        return tr.t(st.note_key)


def _bytes_tile(title: str, st: StageState, tr: Translator) -> TileText:
    note = _note(st, tr)
    if st.status == DONE:
        # Announced sizes are approximate: a finished stage reads "finished"
        # with what it really handled, never "97 %" of an estimate.
        return TileText(title, tr.t("tile.done"), tr.size(st.done_bytes) if st.done_bytes > 0 else "", note)
    known = st.percent is not None or st.total_bytes > 0
    if st.status == ACTIVE:
        right = f"{round(st.fraction * 100)}{NBSP}%" if known else ""
    else:
        right = tr.t(_STATUS_KEY.get(st.status, "tile.pending"))
    if st.total_bytes > 0:
        left = tr.size_of(st.done_bytes, st.total_bytes)
    else:
        left = tr.size(st.done_bytes) if st.done_bytes > 0 else ""
    detail = note or (tr.rate(st.rate) if st.status == ACTIVE and _rate_ok(st.rate) else "")
    return TileText(title, right, left, detail)


def tile_text(r: ReleaseState, kind: str, tr: Translator) -> TileText:
    """Texts of one stage tile. ``kind``: "receive", "verify", or "final"
    ("extract" / "move" are accepted for the final tile). Anything else is a
    programming error and raises ValueError."""
    if kind == RECEIVE:
        return _bytes_tile(tr.t("stage.receive"), r.receive, tr)
    if kind in ("final", EXTRACT, MOVE):
        title = tr.t("stage.move" if r.final.kind == MOVE else "stage.extract")
        return _bytes_tile(title, r.final, tr)
    if kind != VERIFY:
        raise ValueError(f"unknown tile kind: {kind!r}")
    title = tr.t("stage.verify")
    if r.par2_state == PAR2_INLINE:
        return TileText(title, tr.t("tile.inline"),
                        tr.plural("tile.articles_checked", r.health.articles_done),
                        tr.plural("tile.missing", max(0, r.health.missing)))
    running = r.par2_state in (PAR2_VERIFYING, PAR2_REPAIRING) and r.verify.percent is not None
    right = f"{round(r.verify.fraction * 100)}{NBSP}%" if running else ""
    if r.par2_state in _PAR2_KEY:
        return TileText(title, right, tr.plural(_PAR2_KEY[r.par2_state], r.par2_blocks), "")
    detail = tr.plural("tile.missing", r.health.missing) if r.health.missing > 0 \
        and r.par2_state in (PAR2_VERIFYING, PAR2_VERIFIED) else ""
    return TileText(title, right, tr.t(_PAR2_PLAIN[r.par2_state]) if r.par2_state in _PAR2_PLAIN else "", detail)


# Last words after a hyphen that belong to the name, not to a release group.
_HYPHEN_TAILS = {"ray", "dl", "hd", "rip", "ma", "es", "x"}


def _spread_dots(name: str) -> str:
    """Dots become spaces, except inside a short number: "v1.4.1", "5.1"."""
    out = []
    for i, ch in enumerate(name):
        if ch != ".":
            out.append(ch)
            continue
        a = i
        while a > 0 and name[a - 1].isdigit():
            a -= 1
        b = i + 1
        while b < len(name) and name[b].isdigit():
            b += 1
        out.append("." if 1 <= i - a <= 2 and 1 <= b - (i + 1) <= 2 else " ")
    return "".join(out)


def readable_name(raw: str) -> str:
    """A release name fit for reading: "Some.Release.v1.2.1080p-GRP.nzb" ->
    "Some Release v1.2 1080p — GRP". Never raises, never returns "". The raw
    name stays available to the caller for the tooltip."""
    text = "" if raw is None else str(raw)
    chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cc":
            chars.append(" ")
        elif cat != "Cf":
            chars.append(ch)
    text = "".join(chars).strip()
    name = text[:-4] if text.lower().endswith(".nzb") else text
    group = ""
    cut = name.rfind("-")
    if cut > 0:
        head, tail = name[:cut], name[cut + 1:]
        if (tail.isalnum() and not tail.isdigit() and tail.lower() not in _HYPHEN_TAILS
                and any(c in head for c in "._ ")):
            name, group = head, tail
    name = re.sub(r"\s+", " ", _spread_dots(name).replace("_", " ")).strip()
    if name and group:
        name = f"{name} — {group}"
    elif group:
        name = group
    return name or text or "?"


# ---------------------------------------------------------------------------
# Failures, in plain words
# ---------------------------------------------------------------------------

F_PAR2 = "par2_unrepairable"
F_PASSWORD = "password"
F_DISK = "disk_full"
F_SERVER = "server"
F_EXTRACT = "extract_failed"
F_STOPPED = "stopped"
F_UNKNOWN = "unknown"


@dataclass
class Failure:
    code: str
    raw_message: str = ""
    articles_done: int = 0
    articles_total: int = 0
    blocks_needed: int = 0
    blocks_available: int = 0
    disk: str = ""
    kept_dir: str = ""          # where the files of the failed release were put aside
    kept_bytes: int = 0
    dest_touched: bool = False  # files of this release exist in the destination folder


@dataclass
class FailureCard:
    title: str
    text: str
    consequence: str
    figures: List[Tuple[str, str]]
    actions: List[str]          # among "retry" | "open_scratch" | "dismiss" | "journal"
    is_error: bool


_FULL_ACTIONS = ["retry", "open_scratch", "dismiss", "journal"]


def _articles_known(f: Failure) -> bool:
    return f.articles_total > 0 and 0 <= f.articles_done <= f.articles_total


def _blocks_known(f: Failure) -> bool:
    return f.blocks_needed > 0 and 0 <= f.blocks_available < f.blocks_needed


def _figures(f: Failure, tr: Translator) -> List[Tuple[str, str]]:
    """Only figures that are known and coherent."""
    out: List[Tuple[str, str]] = []
    if _articles_known(f):
        out.append((tr.t("figure.articles"),
                    f"{tr.count(f.articles_done)} / {tr.count(f.articles_total)}"))
    if _blocks_known(f):
        out.append((tr.t("figure.blocks_needed"), tr.count(f.blocks_needed)))
        out.append((tr.t("figure.blocks_available"),
                    tr.t("figure.blocks_short", available=tr.count(f.blocks_available),
                         short=tr.count(f.blocks_needed - f.blocks_available))))
    if f.kept_bytes > 0:
        out.append((tr.t("figure.kept"), tr.size(f.kept_bytes)))
    return out


def _par2_text(f: Failure, tr: Translator) -> str:
    missing = f.articles_total - f.articles_done
    if _articles_known(f) and missing > 0 and _blocks_known(f):
        return tr.t("failure.par2.text", missing=tr.count(missing),
                    available=tr.count(f.blocks_available), needed=tr.count(f.blocks_needed))
    if _blocks_known(f):
        return tr.t("failure.par2.text_blocks", needed=tr.count(f.blocks_needed),
                    available=tr.count(f.blocks_available))
    return tr.t("failure.par2.text_plain")


def explain(f: Failure, tr: Translator) -> FailureCard:
    """Turn a failure into what the user reads: what happened, what it means,
    the numbers behind it, what can be done. Figures that are missing or
    contradictory are left out rather than printed, and an unknown failure
    shows its raw message untouched — never an invented explanation."""
    nothing_copied = tr.t("failure.partial_copied" if f.dest_touched else "failure.nothing_copied")
    if f.code == F_PAR2:
        return FailureCard(tr.t("failure.par2.title"), _par2_text(f, tr), nothing_copied,
                           _figures(f, tr), list(_FULL_ACTIONS), True)
    if f.code == F_PASSWORD:
        return FailureCard(tr.t("failure.password.title"), tr.t("failure.password.text"),
                           tr.t("failure.password.consequence"), _figures(f, tr), list(_FULL_ACTIONS), True)
    if f.code == F_DISK:
        text = tr.t("failure.disk.text", disk=f.disk) if f.disk else tr.t("failure.disk.text_plain")
        return FailureCard(tr.t("failure.disk.title"), text, tr.t("failure.disk.consequence"),
                           _figures(f, tr), list(_FULL_ACTIONS), True)
    if f.code == F_SERVER:
        return FailureCard(tr.t("failure.server.title"), tr.t("failure.server.text"),
                           tr.t("failure.server.consequence"), _figures(f, tr),
                           ["retry", "dismiss", "journal"], True)
    if f.code == F_EXTRACT:
        return FailureCard(tr.t("failure.extract.title"), tr.t("failure.extract.text"),
                           nothing_copied, _figures(f, tr), list(_FULL_ACTIONS), True)
    if f.code == F_STOPPED:
        return FailureCard(tr.t("failure.stopped.title"), tr.t("failure.stopped.text"), "",
                           [], ["retry", "dismiss"], False)
    return FailureCard(tr.t("failure.unknown.title"), f.raw_message or "", "", _figures(f, tr),
                       ["journal", "retry", "open_scratch", "dismiss"], True)
