"""Layout of the window, as data.

``build_scene`` turns what there is to show (a ``ViewState``) into a flat list
of drawing operations in logical pixels: rounded rectangles, bars, texts, a
chart, icons, and clickable regions. It imports neither Tk nor Pillow, so the
whole layout is testable without a window (nothing overflows, nothing
overlaps, every state renders) and two renderers can share it: the Tk canvas
of the application and an off-screen Pillow renderer for checks.

Coordinates are in pixels at 100 % scaling; the renderers multiply.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from . import model as m
from .i18n import NBSP, Translator

W = 760
MARGIN = 24
CARD_W = W - 2 * MARGIN
PAD = 22
GAP = 16


# ---------------------------------------------------------------- operations

@dataclass
class Rect:
    x: float; y: float; w: float; h: float
    r: float = 0
    fill: str = ""
    outline: str = ""
    dashed: bool = False


@dataclass
class Bar:
    x: float; y: float; w: float; h: float
    start: float            # 0..1 where the filled part begins
    end: float              # 0..1 where it ends
    track: str = ""
    fill: str = ""


@dataclass
class Text:
    x: float; y: float
    s: str
    size: int
    color: str
    weight: str = "normal"
    anchor: str = "nw"      # nw | ne | n
    font: str = "ui"        # ui | display | mono
    key: str = ""


@dataclass
class Chart:
    x: float; y: float; w: float; h: float
    a: List[float]          # reception, bytes/s
    b: List[float]          # written to destination, bytes/s
    ymax: float
    color_a: str = ""
    color_b: str = ""
    grid: str = ""
    bg: str = ""


@dataclass
class Dot:
    x: float; y: float; r: float
    color: str
    hollow: bool = False


@dataclass
class Icon:
    name: str               # logo | check | alert | plus | sliders | chevron | download | pace | close
    x: float; y: float; size: float
    color: str
    bg: str = ""


@dataclass
class Hit:
    id: str
    x: float; y: float; w: float; h: float
    tooltip: str = ""


@dataclass
class Scene:
    w: int
    h: int
    bg: str
    ops: list = field(default_factory=list)
    hits: List[Hit] = field(default_factory=list)
    journal_rect: Optional[Tuple[float, float, float, float]] = None


# ---------------------------------------------------------------- what to show

@dataclass
class ReadyRow:
    label_key: str
    ok: bool
    detail: str


@dataclass
class ViewState:
    screen: str = "idle"                    # idle | running | ended
    release: Optional[m.ReleaseState] = None
    ended: Optional[object] = None          # a HistoryEntry (success or failure card)
    queue: List[Tuple[str, int]] = field(default_factory=list)      # (raw name, bytes)
    recents: list = field(default_factory=list)                     # HistoryEntry, newest first
    done_today: int = 0
    unseen_failures: list = field(default_factory=list)             # HistoryEntry
    watch_active: bool = False
    watch_folder: str = ""
    theme_setting: str = "auto"
    paused: bool = False
    can_pause: bool = False
    can_stop: bool = False
    chart_recv: List[float] = field(default_factory=list)
    chart_dest: List[float] = field(default_factory=list)
    dest_rate_hint: Optional[float] = None
    ready: List[ReadyRow] = field(default_factory=list)
    panel: str = ""                         # "" | "journal" | "history": replaces the lower cards
    running: bool = False                   # a release is in progress behind an opened card
    journal_last: Tuple[str, str, str] = ("", "", "info")           # (hh:mm:ss, text, level)
    focus: str = ""                         # id of the control holding the keyboard focus
    height: int = 860


Measure = Callable[[str, int, str, str], float]


def _estimate(s: str, size: int, weight: str = "normal", font: str = "ui") -> float:
    return len(s) * size * (0.62 if font == "mono" else 0.56 if weight == "bold" else 0.52)


class _Builder:
    def __init__(self, theme: dict, tr: Translator, measure: Optional[Measure], height: int, focus: str):
        self.t = theme
        self.tr = tr
        self.measure = measure or _estimate
        self.focus = focus
        self.sc = Scene(W, height, theme["bg"])

    # -- primitives ---------------------------------------------------------
    def add(self, op):
        self.sc.ops.append(op)
        return op

    def width(self, s, size, weight="normal", font="ui") -> float:
        return self.measure(s, size, weight, font) if s else 0.0

    def fit(self, s: str, max_w: float, size: int, weight="normal", font="ui") -> str:
        """``s`` shortened with an ellipsis so that it fits ``max_w``."""
        if max_w <= 0:
            return ""
        if self.width(s, size, weight, font) <= max_w:
            return s
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.width(s[:mid].rstrip() + "…", size, weight, font) <= max_w:
                lo = mid
            else:
                hi = mid - 1
        return (s[:lo].rstrip() + "…") if lo > 0 else "…"

    def wrap(self, s: str, max_w: float, size: int, lines: int = 2) -> List[str]:
        words, out, cur = s.split(" "), [], ""
        for i, word in enumerate(words):
            trial = (cur + " " + word).strip()
            if self.width(trial, size) <= max_w or not cur:
                cur = trial
            else:
                out.append(cur)
                cur = word
                if len(out) == lines - 1:
                    cur = " ".join([word] + words[i + 1:])
                    break
        out.append(self.fit(cur, max_w, size))
        return out[:lines]

    def text(self, x, y, s, size, color, weight="normal", anchor="nw", font="ui", key="", max_w=None):
        if max_w is not None:
            s = self.fit(s, max_w, size, weight, font)
        if s:
            self.add(Text(x, y, s, size, color, weight, anchor, font, key))
        return self.width(s, size, weight, font)

    def card(self, y, h, dashed=False, fill=None):
        self.add(Rect(MARGIN, y, CARD_W, h, 14, fill or self.t["surface"],
                      "" if dashed else self.t["line"]))
        if dashed:
            self.add(Rect(MARGIN, y, CARD_W, h, 14, "", self.t["text3"], dashed=True))

    def hit(self, id, x, y, w, h, tooltip=""):
        self.sc.hits.append(Hit(id, x, y, w, h, tooltip))
        if self.focus == id:
            self.add(Rect(x - 3, y - 3, w + 6, h + 6, 12, "", self.t["accent"]))

    def button(self, id, x, y, label, style="secondary", w=None, h=44, icon="", enabled=True, tooltip=""):
        """A button; returns its width."""
        t = self.t
        tw = self.width(label, 14, "bold" if style == "primary" else "normal")
        w = w or (tw + 32 + (22 if icon else 0))
        if style == "primary":
            fill, outline, color, weight = t["accent"], "", t["on_accent"], "bold"
        elif style == "ghost":
            fill, outline, color, weight = "", "", t["text2"], "normal"
        else:
            fill, outline, color, weight = t["surface"], t["line"], t["text"], "normal"
        if not enabled:
            color = t["text3"]
            if style == "primary":
                fill, color = t["inset"], t["text3"]
        if fill or outline:
            self.add(Rect(x, y, w, h, 10, fill, outline))
        tx = x + 16
        if icon:
            self.add(Icon(icon, x + 14, y + (h - 14) / 2, 14, color))
            tx = x + 36
        self.text(tx, y + (h - 19) / 2, label, 14, color, weight, key=f"btn.{id}")
        if enabled:
            self.hit(id, x, y, w, h, tooltip)
        return w

    # -- header ---------------------------------------------------------------
    def header(self, vs: ViewState) -> float:
        t, tr = self.t, self.tr
        y = 20
        self.add(Icon("logo", MARGIN, y + 6, 32, t["accent"], t["surface"]))
        self.text(MARGIN + 44, y + 11, "DLER", 17, t["text"], "bold")
        if vs.watch_active:
            self.add(Dot(MARGIN + 104, y + 22, 3, t["accent"]))
            self.text(MARGIN + 114, y + 14, tr.t("ui.watch_active"), 12, t["text2"])
        label = tr.t("ui.settings")
        bw = self.width(label, 14) + 54
        bx = W - MARGIN - bw
        self.button("settings", bx, y, label, w=bw, icon="sliders")
        segs = [("light", tr.t("ui.theme.light")), ("dark", tr.t("ui.theme.dark")), ("auto", tr.t("ui.theme.auto"))]
        widths = [self.width(lbl, 13) + 24 for _, lbl in segs]
        cw = sum(widths) + 6
        cx = bx - 8 - cw
        self.add(Rect(cx, y, cw, 44, 10, t["inset"], t["line"]))
        x = cx + 3
        for (name, lbl), sw in zip(segs, widths):
            on = vs.theme_setting == name
            if on:
                self.add(Rect(x, y + 3, sw, 38, 7, t["surface"], t["line"]))
            self.text(x + 12, y + 13, lbl, 13, t["text"] if on else t["text2"], "bold" if on else "normal",
                      key=f"theme.{name}")
            self.hit(f"theme.{name}", x, y + 3, sw, 38)
            x += sw
        return y + 44 + GAP

    def failure_banner(self, vs: ViewState, y: float) -> float:
        if not vs.unseen_failures:
            return y
        t, tr = self.t, self.tr
        first = vs.unseen_failures[0]
        self.add(Rect(MARGIN, y, CARD_W, 44, 10, t["surface"], t["red"]))
        self.add(Icon("alert", MARGIN + 14, y + 14, 16, t["red"]))
        see = tr.t("ui.fail.see")
        sw = self.width(see, 13, "bold") + 28
        text = tr.plural("ui.fail.banner", len(vs.unseen_failures), name=m.readable_name(first.name))
        self.text(MARGIN + 40, y + 13, text, 13, t["text"], max_w=CARD_W - 60 - sw)
        self.text(W - MARGIN - sw + 14, y + 13, see, 13, t["red"], "bold")
        self.hit(f"recent.{first.id}", W - MARGIN - sw, y, sw, 44)
        return y + 44 + GAP

    # -- running ----------------------------------------------------------------
    def stage_tile(self, r: m.ReleaseState, kind: str, x: float, y: float, w: float, color: str) -> None:
        t, tr = self.t, self.tr
        st = {"receive": r.receive, "verify": r.verify, "final": r.final}[kind]
        tx = m.tile_text(r, kind, tr)
        self.add(Rect(x, y, w, 92, 10, t["inset"]))
        status = st.status
        if kind == "verify":                      # the verify tile follows what the check is doing
            status = (m.ACTIVE if r.par2_state in (m.PAR2_VERIFYING, m.PAR2_REPAIRING)
                      or (r.par2_state == m.PAR2_INLINE and r.receive.status == m.ACTIVE)
                      else m.FAILED if r.par2_state == m.PAR2_IMPOSSIBLE
                      else m.PENDING if r.par2_state == m.PAR2_INLINE and r.receive.status == m.PENDING
                      else m.DONE)
        if status == m.DONE:
            self.add(Icon("check", x + 12, y + 13, 14, t["accent"]))
        elif status == m.FAILED:
            self.add(Dot(x + 19, y + 20, 4, t["red"]))
        elif status == m.ACTIVE:
            self.add(Dot(x + 19, y + 20, 4, color))
        else:
            self.add(Dot(x + 19, y + 20, 4, t["text3"], hollow=True))
        muted = status in (m.PENDING, m.SKIPPED)
        rw = self.text(x + w - 14, y + 12, tx.right, 13 if "%" in tx.right else 12,
                       t["text"] if "%" in tx.right else t["text2"],
                       "bold" if "%" in tx.right else "normal", anchor="ne", key=f"tile.{kind}.right")
        self.text(x + 32, y + 12, tx.title, 13, t["text2"] if muted else t["text"], "bold",
                  max_w=w - 46 - rw - 8)
        if kind == "verify":
            frac = r.receive.fraction if r.par2_state == m.PAR2_INLINE else (
                1.0 if status == m.DONE else r.verify.fraction)
        else:
            frac = 1.0 if status == m.DONE else st.fraction
        self.add(Bar(x + 14, y + 40, w - 28, 6, 0.0, frac, t["line"], t["red"] if status == m.FAILED else color))
        dw = self.text(x + w - 14, y + 58, tx.detail, 12, t["text2"], anchor="ne", key=f"tile.{kind}.detail",
                       max_w=w - 28)
        self.text(x + 14, y + 58, tx.left, 12, t["text2"], key=f"tile.{kind}.left", max_w=w - 28 - dw - 8)

    def hero(self, vs: ViewState, y: float) -> float:
        t, tr, r = self.t, self.tr, vs.release
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        # big figure: the rate of the stage that matters now
        if r.receive.status == m.ACTIVE and not r.paused:
            rate, cap = r.receive.rate, tr.t("ui.rate.receive", n=tr.count(r.health.connections))
        elif r.final.status == m.ACTIVE:
            rate, cap = r.final.rate, tr.t("ui.rate.move" if r.final.kind == m.MOVE else "ui.rate.extract")
        else:
            rate, cap = 0.0, tr.t("ui.rate.idle")
        number, _, unit = tr.rate(rate if m._rate_ok(rate) else 0).partition(NBSP)
        uw = self.width(unit, 15)
        nw = self.width(number, 44, "bold", "display")
        right_w = max(nw + 6 + uw, self.width(cap, 12)) + 8
        text_w = inner - right_w - 16

        phrase = self.wrap(m.headline(r, tr, vs.dest_rate_hint), text_w, 14, 2)
        pace = m.limiter_sentence(r, tr)
        top = 22 + 14 + 6 + 27 + 6 + 20 * len(phrase)
        h = top + 18 + 92 + (14 + 1 + 13 + 16 + 18 if pace else 22)
        self.card(y, h)
        over = tr.t("ui.now", pos=r.queue_pos, n=r.queue_len) if r.queue_len > 1 else tr.t("ui.now_single")
        self.text(x, y + 22, over, 11, t["text3"], "bold")
        self.text(x, y + 40, m.readable_name(r.raw_name), 21, t["text"], "bold", font="display", max_w=text_w)
        self.hit("title", x, y + 40, text_w, 27, tooltip=r.raw_name)
        for i, line in enumerate(phrase):
            self.text(x, y + 73 + 20 * i, line, 14, t["text2"], key=f"phrase.{i}")
        rx = MARGIN + CARD_W - PAD
        self.text(rx, y + 44, unit, 15, t["text2"], anchor="ne", key="big.unit")
        self.text(rx - uw - 6, y + 18, number, 44, t["text"], "bold", anchor="ne", font="display", key="big.number")
        self.text(rx, y + 76, cap, 12, t["text3"], anchor="ne", key="big.caption")
        ty = y + top + 18
        tw = (inner - 24) / 3
        self.stage_tile(r, "receive", x, ty, tw, t["accent"])
        self.stage_tile(r, "verify", x + tw + 12, ty, tw, t["accent_soft"])
        self.stage_tile(r, "final", x + 2 * (tw + 12), ty, tw, t["blue"])
        if pace:
            py = ty + 92 + 14
            self.add(Rect(x, py, inner, 1, 0, t["line"]))
            self.add(Icon("pace", x, py + 13, 16, t["blue"]))
            self.text(x + 26, py + 13, pace, 12, t["text2"], key="pace", max_w=inner - 26)
        return y + h + GAP

    def chart(self, vs: ViewState, y: float, chart_h: float) -> float:
        t, tr, r = self.t, self.tr, vs.release
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        h = 16 + 18 + 10 + chart_h + 6 + 14 + 14
        self.card(y, h)
        self.text(x, y + 16, tr.t("ui.chart.title"), 13, t["text"], "bold")
        rx = x + inner
        for label, rate, color in ((tr.t("ui.chart.dest"), r.final.rate if r.final.status == m.ACTIVE else 0, t["blue"]),
                                   (tr.t("ui.chart.receive"), r.receive.rate if r.receive.status == m.ACTIVE else 0, t["accent"])):
            value = tr.rate(rate if m._rate_ok(rate) else 0)
            vw = self.text(rx, y + 17, value, 12, t["text"], anchor="ne", key=f"legend.{label}")
            lw = self.text(rx - vw - 5, y + 17, label, 12, t["text2"], anchor="ne")
            self.add(Rect(rx - vw - 5 - lw - 24, y + 24, 18, 2, 0, color))
            rx -= vw + lw + 5 + 24 + 18
        peak = max([1.0] + vs.chart_recv + vs.chart_dest)
        ymax = _nice_ceiling(peak)
        self.add(Chart(x, y + 44, inner, chart_h, list(vs.chart_recv), list(vs.chart_dest), ymax,
                       t["accent"], t["blue"], t["line"], t["surface"]))
        ly = y + 44 + chart_h + 6
        self.text(x, ly, tr.t("ui.chart.start"), 11, t["text3"])
        self.text(x + inner / 2, ly, tr.t("ui.chart.scale", rate=tr.rate(ymax)), 11, t["text3"], anchor="n")
        self.text(x + inner, ly, tr.t("ui.chart.now"), 11, t["text3"], anchor="ne")
        return y + h + GAP

    def details(self, vs: ViewState, y: float) -> float:
        t, tr, r = self.t, self.tr, vs.release
        h_ = r.health
        self.card(y, 62)
        left_recv = max(0, r.receive.total_bytes - r.receive.done_bytes)
        left_final = max(0, (r.final.total_bytes or r.receive.total_bytes) - r.final.done_bytes)

        def free(n, need):
            if n < 0:
                return "—", "", t["text"]
            return tr.size(n), tr.t("ui.detail.free"), (t["amber"] if n < need else t["text"])

        sfree, sfx1, c1 = free(h_.scratch_free, left_recv)
        dfree, sfx2, c2 = free(h_.dest_free, left_final)
        cells = [
            (tr.t("ui.detail.connections"), tr.count(h_.connections), f"/ {tr.count(h_.connections_max)}", t["text"]),
            (tr.t("ui.detail.articles"), tr.count(h_.articles_done), f"/ {tr.count(h_.articles_total)}", t["text"]),
            (tr.t("ui.detail.ram"), tr.size(h_.ram_used) if h_.ram_budget > 0 else "—",
             f"/ {tr.size(h_.ram_budget)}" if h_.ram_budget > 0 else "", t["text"]),
            (tr.t("ui.detail.scratch", disk=h_.scratch_disk).strip(), sfree, sfx1, c1),
            (tr.t("ui.detail.dest", disk=h_.dest_disk).strip(), dfree, sfx2, c2),
        ]
        cw = CARD_W / len(cells)
        for i, (label, value, suffix, color) in enumerate(cells):
            cx = MARGIN + i * cw
            if i:
                self.add(Rect(cx, y + 12, 1, 38, 0, t["line"]))
            self.text(cx + 14, y + 11, label, 11, t["text3"], max_w=cw - 22)
            vw = self.text(cx + 14, y + 30, value, 14, color, "bold", key=f"detail.{i}", max_w=cw - 22)
            self.text(cx + 14 + vw + 5, y + 32, suffix, 12, t["text3"], key=f"detail.{i}.s", max_w=cw - 27 - vw)
        return y + 62 + GAP

    def list_card(self, y: float, bottom: float, title: str, rows: list, empty: str, link: str = "",
                  link_id: str = "", row_h: int = 44) -> float:
        """A titled list that takes the room left down to ``bottom``."""
        t = self.t
        avail = bottom - y
        if avail < 40 + row_h:
            return y
        n = int((avail - 48) // row_h)
        shown = rows[:n]
        more = len(rows) - len(shown)
        if more > 0 and n >= 1:                     # last line says how many are not shown
            shown = rows[:n - 1]
            more = len(rows) - len(shown)
        lines = max(1, len(shown) + (1 if more > 0 else 0))
        h = 14 + 26 + lines * row_h + 8
        self.card(y, h)
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        self.text(x, y + 14, title, 13, t["text"], "bold")
        if link:
            lw = self.width(link, 12)
            self.text(x + inner, y + 15, link, 12, t["accent"], anchor="ne")
            if link_id:
                self.hit(link_id, x + inner - lw - 6, y + 6, lw + 12, 32)
        ry = y + 40
        if not rows:
            self.add(Rect(x, ry, inner, 1, 0, t["line"]))
            self.text(x, ry + (row_h - 17) / 2, empty, 13, t["text3"])
            return y + h + GAP
        for row in shown:
            self.add(Rect(x, ry, inner, 1, 0, t["line"]))
            icon, name, right, right_color, hit_id, tip = row
            nx = x
            if icon:
                self.add(Icon(icon[0], x, ry + (row_h - 16) / 2, 16, icon[1]))
                nx = x + 28
            rw = self.text(x + inner, ry + (row_h - 16) / 2, right, 12, right_color, anchor="ne")
            self.text(nx, ry + (row_h - 17) / 2, name, 13, t["text"], max_w=inner - (nx - x) - rw - 16)
            if hit_id:
                self.hit(hit_id, x - 6, ry + 1, inner + 12, row_h - 2, tip)
            ry += row_h
        if more > 0:
            self.add(Rect(x, ry, inner, 1, 0, t["line"]))
            self.text(x, ry + (row_h - 16) / 2, self.tr.t("ui.queue.more", n=more), 12, t["text3"])
        return y + h + GAP

    def recents_rows(self, vs: ViewState) -> list:
        t, tr = self.t, self.tr
        rows = []
        for e in vs.recents:
            name = m.readable_name(e.name)
            if e.outcome == "failed":
                title = m.explain(m.Failure(e.reason_code, e.message), tr).title
                rows.append((("alert", t["red"]), name, title, t["red"], f"recent.{e.id}", e.name))
            elif e.outcome == "stopped":
                rows.append((("alert", t["text3"]), name, tr.t("ui.outcome.stopped"), t["text2"], f"recent.{e.id}", e.name))
            else:
                bits = [tr.size(e.size_bytes)] if e.size_bytes > 0 else []
                if e.total_s > 0:
                    bits.append(tr.duration(e.total_s))
                if e.outcome == "repaired":
                    bits.append(tr.t("ui.outcome.repaired"))
                rows.append((("check", t["accent"]), name, " · ".join(bits), t["text2"], f"recent.{e.id}", e.name))
        return rows

    def footer(self, vs: ViewState) -> None:
        t, tr = self.t, self.tr
        y = self.sc.h - MARGIN - 44
        x = MARGIN
        x += self.button("add", x, y, tr.t("ui.btn.add"), "primary", icon="plus") + 8
        if vs.screen == "running":
            x += self.button("pause", x, y, tr.t("ui.btn.resume" if vs.paused else "ui.btn.pause"),
                             enabled=vs.can_pause) + 8
            x += self.button("stop", x, y, tr.t("ui.btn.stop_all" if vs.queue else "ui.btn.stop"),
                             enabled=vs.can_stop) + 8
        elif vs.screen == "idle":
            self.text(x + 8, y + 14, tr.t("ui.idle.status"), 12, t["text3"])
            x += self.width(tr.t("ui.idle.status"), 12) + 24
        if vs.screen == "ended" and vs.running:
            x += self.button("back_running", x, y, tr.t("ui.btn.back_running")) + 8
        label = tr.t("ui.btn.back" if vs.panel else "ui.btn.journal")
        lw = self.width(label, 12, "bold") + 30
        jx = W - MARGIN - lw
        self.text(jx + 8, y + 14, label, 12, t["text"], "bold")
        self.add(Icon("chevron", jx + lw - 20, y + 16, 12, t["text"]))
        stamp, last, level = vs.journal_last
        room = jx - x - 16
        if last and not vs.panel and room > 120:
            color = t["red"] if level == "error" else t["amber"] if level == "warning" else t["text2"]
            sw = self.width(stamp, 12, font="mono")
            lt = self.fit(last, room - sw - 12, 12)
            tw = self.width(lt, 12)
            self.text(jx - 8 - tw - 10 - sw, y + 14, stamp, 12, t["text3"], font="mono", key="journal.stamp")
            self.text(jx - 8 - tw, y + 14, lt, 12, color, key="journal.last")
        self.hit("journal", jx, y, lw, 44)

    def running(self, vs: ViewState) -> None:
        y = self.header(vs)
        y = self.failure_banner(vs, y)
        y = self.hero(vs, y)
        bottom = self.sc.h - MARGIN - 44 - GAP
        if vs.panel:
            self.panel(vs, y, bottom)
        else:
            room = bottom - y
            if room >= 172 + GAP + 62:
                y = self.chart(vs, y, 96 if room >= 400 else 72)
            if bottom - y >= 62:
                y = self.details(vs, y)
            tr = self.tr
            rows = [(None, m.readable_name(name), tr.size(size) if size > 0 else "", self.t["text2"], "", name)
                    for name, size in vs.queue]
            link = tr.plural("ui.queue.done_today", vs.done_today) if vs.done_today else ""
            self.list_card(y, bottom, tr.t("ui.queue.title"), rows, tr.t("ui.queue.empty"), link, "history")
        self.footer(vs)

    def panel(self, vs: ViewState, y: float, bottom: float) -> None:
        """The journal, or the history, in place of the lower cards."""
        if vs.panel == "history":
            self.list_card(y, bottom, self.tr.t("ui.history.title"), self.recents_rows(vs),
                           self.tr.t("ui.recents.none"))
            return
        h = max(120, bottom - y)
        self.card(y, h)
        self.text(MARGIN + PAD, y + 14, self.tr.t("ui.btn.journal"), 13, self.t["text"], "bold")
        self.sc.journal_rect = (MARGIN + 12, y + 42, CARD_W - 24, h - 54)

    # -- idle -------------------------------------------------------------------
    def idle(self, vs: ViewState) -> None:
        t, tr = self.t, self.tr
        y = self.header(vs)
        y = self.failure_banner(vs, y)
        bottom = self.sc.h - MARGIN - 44 - GAP
        if vs.panel:
            self.panel(vs, y, bottom)
            self.footer(vs)
            return
        h = 264 if vs.watch_active else 240
        self.card(y, h, dashed=True)
        cx = W / 2
        self.add(Icon("download", cx - 22, y + 28, 44, t["accent"]))
        self.text(cx, y + 84, tr.t("ui.idle.title"), 22, t["text"], "bold", anchor="n", font="display")
        self.text(cx, y + 120, tr.t("ui.idle.text1"), 14, t["text2"], anchor="n")
        self.text(cx, y + 140, tr.t("ui.idle.text2"), 14, t["text2"], anchor="n")
        label = tr.t("ui.btn.choose")
        bw = self.width(label, 14, "bold") + 36
        self.button("add", cx - bw / 2, y + 176, label, "primary", w=bw)
        if vs.watch_active:
            self.text(cx, y + 232, tr.t("ui.idle.watch", folder=vs.watch_folder), 12, t["text3"], anchor="n",
                      max_w=CARD_W - 60)
        self.hit("drop", MARGIN, y, CARD_W, 168)
        y += h + GAP
        if vs.ready:
            all_ok = all(r.ok for r in vs.ready)
            rows = [(("check", t["accent"]) if r.ok else ("alert", t["red"]),
                     tr.t(r.label_key), r.detail, t["text2"] if r.ok else t["red"],
                     "" if r.ok else "settings", "") for r in vs.ready]
            y = self._ready_card(y, tr.t("ui.ready.title" if all_ok else "ui.ready.title_bad"), rows)
        self.list_card(y, bottom, tr.t("ui.recents"), self.recents_rows(vs), tr.t("ui.recents.none"), row_h=44)
        self.footer(vs)

    def _ready_card(self, y: float, title: str, rows: list) -> float:
        t = self.t
        h = 14 + 26 + len(rows) * 40 + 8
        self.card(y, h)
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        self.text(x, y + 14, title, 13, t["text"], "bold")
        ry = y + 40
        for icon, label, detail, color, hit_id, _tip in rows:
            self.add(Rect(x, ry, inner, 1, 0, t["line"]))
            self.add(Icon(icon[0], x, ry + 12, 16, icon[1]))
            self.text(x + 28, ry + 11, label, 13, t["text"], max_w=140)
            self.text(x + 178, ry + 11, detail, 13, color, max_w=inner - 178)
            if hit_id:
                self.hit(hit_id + ".ready", x - 6, ry + 1, inner + 12, 38)
            ry += 40
        return y + h + GAP

    # -- ended --------------------------------------------------------------------
    def ended(self, vs: ViewState) -> None:
        y = self.header(vs)
        e = vs.ended
        others = [f for f in vs.unseen_failures if f.id != getattr(e, "id", None)]
        y = self.failure_banner(ViewState(unseen_failures=others), y)
        bottom = self.sc.h - MARGIN - 44 - GAP
        if vs.panel:
            self.panel(vs, y, bottom)
        else:
            y = self.failure_card(e, y) if e.outcome in ("failed", "stopped") else self.success_card(e, y)
            self.list_card(y, bottom, self.tr.t("ui.recents"),
                           [r for r in self.recents_rows(vs) if r[4] != f"recent.{e.id}"],
                           self.tr.t("ui.recents.none"))
        self.footer(vs)

    def success_card(self, e, y: float) -> float:
        t, tr = self.t, self.tr
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        total = max(e.total_s, e.receive_s, e.final_offset_s + e.final_s, 0.001)
        big = tr.duration(e.total_s) if e.total_s > 0 else ""
        bw = max(self.width(big, 32, "bold", "display"), self.width(tr.t("ui.end.caption"), 12)) + 8
        text_w = inner - bw - 16
        key = "ui.end.summary" if e.files_count > 0 else "ui.end.summary_nofiles"
        summary = self.wrap(tr.t(key, files=tr.count(e.files_count), size=tr.size(e.size_bytes),
                                 path=e.dest_path or "—"), text_w, 14, 2)
        rows = [("stage.receive", 0.0, e.receive_s, t["accent"],
                 self._avg(e.receive_s, e.size_bytes))]
        if e.outcome == "repaired":
            vnote = tr.plural("tile.par2_repaired", e.blocks_needed)
        elif e.verify_s > 0:
            lost = e.articles_total - e.articles_done if 0 < e.articles_done < e.articles_total else 0
            vnote = (tr.plural("ui.end.par2_missing", lost, time=tr.duration(e.verify_s)) if lost
                     else tr.t("ui.end.par2_full", time=tr.duration(e.verify_s)))
        else:
            vnote = tr.t("tile.par2_not_needed")
        rows.append(("stage.verify", e.verify_offset_s if e.verify_s > 0 else 0.0,
                     e.verify_s if e.verify_s > 0 else e.receive_s, t["accent_soft"], vnote))
        if e.final_s > 0:
            rows.append(("stage.move" if e.final_kind == "move" else "stage.extract", e.final_offset_s, e.final_s,
                         t["blue"], self._avg(e.final_s, e.size_bytes)))
        gain = e.receive_s - e.final_offset_s if e.final_s > 0 and 0 < e.final_offset_s < e.receive_s else 0
        top = 22 + 14 + 6 + 27 + 6 + 20 * len(summary)
        h = top + 18 + 22 * len(rows) + 8 + 1 + 14 + 44 + 18
        self.card(y, h)
        self.add(Icon("check", x, y + 21, 14, t["accent"]))
        self.text(x + 22, y + 22, tr.t("ui.end.repaired" if e.outcome == "repaired" else "ui.end.done"),
                  11, t["accent"], "bold")
        self.text(x, y + 40, m.readable_name(e.name), 21, t["text"], "bold", font="display", max_w=text_w)
        for i, line in enumerate(summary):
            self.text(x, y + 73 + 20 * i, line, 14, t["text2"])
        rx = x + inner
        self.text(rx, y + 22, big, 32, t["text"], "bold", anchor="ne", font="display")
        self.text(rx, y + 64, tr.t("ui.end.caption"), 12, t["text3"], anchor="ne")
        ry = y + top + 18
        note_w = 230
        track_x, track_w = x + 84, inner - 84 - note_w - 14
        for key, offset, dur, color, note in rows:
            self.text(x, ry - 2, tr.t(key), 13, t["text"], "bold")
            a = min(1.0, max(0.0, offset / total))
            b = min(1.0, max(a, (offset + dur) / total))
            self.add(Bar(track_x, ry + 4, track_w, 8, a, b, t["inset"], color))
            self.text(rx, ry - 1, note, 12, t["text2"], anchor="ne", max_w=note_w)
            ry += 22
        ry += 8
        self.add(Rect(x, ry, inner, 1, 0, t["line"]))
        by = ry + 14
        bwid = self.width(tr.t("ui.btn.open_folder"), 14, "bold") + 32
        self.button("open_dest", rx - bwid, by, tr.t("ui.btn.open_folder"), "primary", w=bwid,
                    enabled=bool(e.dest_path))
        if gain > 0:
            self.text(x, by + 13, tr.t("ui.end.gain", time=tr.duration(gain)), 12, t["text2"],
                      max_w=inner - bwid - 16)
        return y + h + GAP

    def _avg(self, seconds: float, size: int) -> str:
        if seconds <= 0:
            return ""
        if size <= 0:
            return self.tr.duration(seconds)
        return self.tr.t("ui.end.avg", time=self.tr.duration(seconds), rate=self.tr.rate(size / seconds))

    def failure_card(self, e, y: float) -> float:
        t, tr = self.t, self.tr
        x = MARGIN + PAD
        inner = CARD_W - 2 * PAD
        f = m.Failure(e.reason_code or ("stopped" if e.outcome == "stopped" else ""), e.message,
                      e.articles_done, e.articles_total, e.blocks_needed, e.blocks_available,
                      e.disk, e.kept_dir, e.kept_bytes,
                      bool((getattr(e, "extra", None) or {}).get("dest_touched")))
        card = m.explain(f, tr)
        color = t["red"] if card.is_error else t["text2"]
        lines = self.wrap(card.text, inner - 32, 14, 3) if card.text else []
        cons = self.wrap(card.consequence, inner - 32, 14, 2) if card.consequence else []
        figures = card.figures[:4]
        labels = {"retry": "ui.btn.retry", "open_scratch": "ui.btn.open_scratch",
                  "dismiss": "ui.btn.dismiss", "journal": "ui.btn.see_journal"}
        actions = [a for a in card.actions if a in labels
                   and not (a == "open_scratch" and not e.kept_dir) and not (a == "retry" and not e.nzb_path)]
        body = 20 * (len(lines) + len(cons))
        h = 20 + 14 + 6 + 22 + 8 + body + (14 + 56 if figures else 0) + 14 + 44 + 18
        self.card(y, h)
        self.add(Icon("alert", x, y + 20, 20, color))
        tx = x + 32
        self.text(tx, y + 20, card.title.upper(), 11, color, "bold")
        self.text(tx, y + 40, m.readable_name(e.name), 16, t["text"], "bold", font="display", max_w=inner - 32)
        ly = y + 70
        for line in lines:
            self.text(tx, ly, line, 14, t["text2"])
            ly += 20
        for line in cons:
            self.text(tx, ly, line, 14, t["text"])
            ly += 20
        if figures:
            fy = ly + 14
            self.add(Rect(x, fy, inner, 56, 10, t["inset"]))
            cw = inner / len(figures)
            for i, (label, value) in enumerate(figures):
                self.text(x + 14 + i * cw, fy + 10, label, 11, t["text3"], max_w=cw - 20)
                self.text(x + 14 + i * cw, fy + 28, value, 14, t["text"], "bold", max_w=cw - 20)
            ly = fy + 56
        by = ly + 14
        bx = x
        for a in actions:
            bx += self.button(a, bx, by, tr.t(labels[a])) + 8
        return y + h + GAP


def _nice_ceiling(v: float) -> float:
    """Smallest of 1, 2, 5 x a power of 1024-based units that is >= v."""
    unit = 1024.0
    while unit * 1000 < v:
        unit *= 1024.0
    for step in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1024):
        if unit * step >= v:
            return unit * step
    return unit * 1024


def build_scene(vs: ViewState, theme: dict, tr: Translator, measure: Optional[Measure] = None) -> Scene:
    """The window for ``vs``. A missing release or card falls back to the idle
    screen rather than raising: the view must always have something to draw."""
    b = _Builder(theme, tr, measure, max(560, int(vs.height)), vs.focus)
    if vs.screen == "running" and vs.release is not None:
        b.running(vs)
    elif vs.screen == "ended" and vs.ended is not None:
        b.ended(vs)
    else:
        b.idle(vs)
    return b.sc
