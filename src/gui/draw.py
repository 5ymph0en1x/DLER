"""Pillow rendering of scene operations.

Tk 8.6 does not anti-alias shapes on Windows, so everything that is not text
is drawn here at ``ss`` times the size and reduced. Used two ways:

* by the window: ``render_static`` (cards, dots, icons — cached, they rarely
  change) and ``render_live`` (one small image per bar or chart, redrawn when
  its values change); texts stay native Tk items;
* off screen: ``render_scene`` draws everything, texts included, to check
  every screen in both themes without opening a window.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

from . import scene as sc

SS = 3


def _rgb(color: str) -> Tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


# ---------------------------------------------------------------- fonts (off-screen only)

_FONT_FILES = {
    ("ui", "normal"): ("segoeui.ttf", "arial.ttf"), ("ui", "bold"): ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"),
    ("display", "normal"): ("segoeui.ttf", "arial.ttf"), ("display", "bold"): ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"),
    ("mono", "normal"): ("CascadiaMono.ttf", "consola.ttf", "cour.ttf"), ("mono", "bold"): ("consolab.ttf", "courbd.ttf"),
}


@lru_cache(maxsize=256)
def font(size: int, weight: str = "normal", family: str = "ui"):
    for name in _FONT_FILES.get((family, weight), ()) + _FONT_FILES[("ui", "normal")]:
        try:
            return ImageFont.truetype(name, max(1, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def measure(s: str, size: int, weight: str = "normal", family: str = "ui") -> float:
    """Text width in logical pixels (off-screen equivalent of the Tk measure)."""
    return float(font(size, weight, family).getlength(s)) if s else 0.0


# ---------------------------------------------------------------- shapes

def _rect(d: ImageDraw.ImageDraw, op: sc.Rect, k: float, ox: float = 0, oy: float = 0) -> None:
    x0, y0 = (op.x - ox) * k, (op.y - oy) * k
    x1, y1 = x0 + op.w * k, y0 + op.h * k
    r = min(op.r * k, (x1 - x0) / 2, (y1 - y0) / 2)
    lw = max(1, int(round(k)))
    if op.dashed:
        _dashed(d, x0, y0, x1, y1, r, op.outline, max(1, int(round(1.5 * k))), k)
        return
    if op.w <= 1.01 or op.h <= 1.01:                  # hairline
        d.rectangle([x0, y0, max(x1, x0 + lw) - 1, max(y1, y0 + lw) - 1], fill=op.fill or op.outline)
        return
    d.rounded_rectangle([x0, y0, x1 - 1, y1 - 1], radius=r, fill=op.fill or None,
                        outline=op.outline or None, width=lw if op.outline else 0)


def _dashed(d, x0, y0, x1, y1, r, color, lw, k) -> None:
    dash, gap = 7 * k, 5 * k

    def line(ax, ay, bx, by):
        length = math.hypot(bx - ax, by - ay)
        n = max(1, int(length // (dash + gap)))
        step = length / n
        for i in range(n):
            a = i * step
            b = a + step * dash / (dash + gap)
            d.line([ax + (bx - ax) * a / length, ay + (by - ay) * a / length,
                    ax + (bx - ax) * b / length, ay + (by - ay) * b / length], fill=color, width=lw)

    line(x0 + r, y0, x1 - r, y0); line(x1, y0 + r, x1, y1 - r)
    line(x1 - r, y1, x0 + r, y1); line(x0, y1 - r, x0, y0 + r)
    for cx, cy, a in ((x0, y0, 180), (x1 - 2 * r, y0, 270), (x1 - 2 * r, y1 - 2 * r, 0), (x0, y1 - 2 * r, 90)):
        d.arc([cx, cy, cx + 2 * r, cy + 2 * r], a + 20, a + 70, fill=color, width=lw)


def _dot(d, op: sc.Dot, k, ox=0, oy=0) -> None:
    x, y, r = (op.x - ox) * k, (op.y - oy) * k, op.r * k
    if op.hollow:
        d.ellipse([x - r, y - r, x + r, y + r], outline=op.color, width=max(1, int(round(1.5 * k))))
    else:
        d.ellipse([x - r, y - r, x + r, y + r], fill=op.color)


def _icon(d, op: sc.Icon, k, ox=0, oy=0) -> None:
    x, y, s = (op.x - ox) * k, (op.y - oy) * k, op.size * k
    c = op.color
    w = max(1, int(round(s / 9)))

    def P(px, py):
        return (x + px * s, y + py * s)

    def line(*pts, width=w):
        d.line([P(*p) for p in pts], fill=c, width=width, joint="curve")
        for p in (pts[0], pts[-1]):                    # round caps
            cx, cy = P(*p)
            d.ellipse([cx - width / 2, cy - width / 2, cx + width / 2, cy + width / 2], fill=c)

    n = op.name
    if n == "logo":
        d.rounded_rectangle([x, y, x + s, y + s], radius=s / 4, fill=op.bg or None, outline=None)
        lw = max(1, int(round(s / 15)))
        line((0.5, 0.25), (0.5, 0.63), width=lw)
        line((0.34, 0.48), (0.5, 0.64), (0.66, 0.48), width=lw)
        line((0.31, 0.76), (0.69, 0.76), width=lw)
    elif n in ("check", "alert"):
        lw = max(1, int(round(s / 11)))
        d.ellipse([x + lw / 2, y + lw / 2, x + s - lw / 2, y + s - lw / 2], outline=c, width=lw)
        if n == "check":
            line((0.31, 0.52), (0.44, 0.65), (0.69, 0.38), width=lw)
        else:
            line((0.5, 0.28), (0.5, 0.56), width=lw)
            cx, cy = P(0.5, 0.72)
            d.ellipse([cx - lw * 0.8, cy - lw * 0.8, cx + lw * 0.8, cy + lw * 0.8], fill=c)
    elif n == "plus":
        lw = max(1, int(round(s / 7)))
        line((0.5, 0.14), (0.5, 0.86), width=lw); line((0.14, 0.5), (0.86, 0.5), width=lw)
    elif n == "sliders":
        lw = max(1, int(round(s / 10)))
        line((0.1, 0.3), (0.9, 0.3), width=lw); line((0.1, 0.7), (0.9, 0.7), width=lw)
        for px, py in ((0.66, 0.3), (0.34, 0.7)):
            cx, cy = P(px, py)
            rr = s * 0.13
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=op.bg or c, outline=c, width=lw)
    elif n == "chevron":
        line((0.2, 0.65), (0.5, 0.35), (0.8, 0.65), width=max(1, int(round(s / 8))))
    elif n == "download":
        lw = max(1, int(round(s / 20)))
        line((0.5, 0.16), (0.5, 0.6), width=lw); line((0.34, 0.44), (0.5, 0.6), (0.66, 0.44), width=lw)
        line((0.18, 0.64), (0.18, 0.78), (0.24, 0.84), (0.76, 0.84), (0.82, 0.78), (0.82, 0.64), width=lw)
    elif n == "pace":
        lw = max(1, int(round(s / 10)))
        d.arc([x + lw, y + s * 0.2, x + s - lw, y + s * 1.2], 200, 340, fill=c, width=lw)
        line((0.5, 0.74), (0.66, 0.42), width=lw)
        cx, cy = P(0.5, 0.76)
        d.ellipse([cx - lw, cy - lw, cx + lw, cy + lw], fill=c)


def _draw_static(d, ops, k, ox=0, oy=0) -> None:
    for op in ops:
        if isinstance(op, sc.Rect):
            _rect(d, op, k, ox, oy)
        elif isinstance(op, sc.Dot):
            _dot(d, op, k, ox, oy)
        elif isinstance(op, sc.Icon):
            _icon(d, op, k, ox, oy)


def render_static(scene: sc.Scene, scale: float = 1.0, ss: int = SS) -> Image.Image:
    """Cards, hairlines, dots and icons of the whole window, as one opaque image."""
    k = scale * ss
    img = Image.new("RGB", (max(1, int(scene.w * k)), max(1, int(scene.h * k))), scene.bg)
    _draw_static(ImageDraw.Draw(img), scene.ops, k)
    return img.resize((int(scene.w * scale), int(scene.h * scale)), Image.LANCZOS)


def render_bar(op: sc.Bar, scale: float = 1.0, ss: int = SS) -> Image.Image:
    """A progress bar with transparent corners."""
    k = scale * ss
    w, h = max(1, int(op.w * k)), max(1, int(op.h * k))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r = h / 2
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=op.track)
    a = min(1.0, max(0.0, op.start))
    b = min(1.0, max(a, op.end))
    if b > a:
        x0, x1 = a * w, max(a * w + h, b * w)          # never thinner than a dot
        d.rounded_rectangle([x0, 0, min(w, x1) - 1, h - 1], radius=r, fill=op.fill)
    return img.resize((max(1, int(op.w * scale)), max(1, int(op.h * scale))), Image.LANCZOS)


def render_chart(op: sc.Chart, scale: float = 1.0, ss: int = SS) -> Image.Image:
    k = scale * ss
    w, h = max(1, int(op.w * k)), max(1, int(op.h * k))
    img = Image.new("RGB", (w, h), op.bg)
    d = ImageDraw.Draw(img, "RGBA")
    lw = max(1, int(round(k)))
    top, base = 6 * k, h - 4 * k
    for frac in (0.0, 0.5, 1.0):
        y = base - (base - top) * frac
        d.line([0, y, w, y], fill=op.grid, width=lw)
    ymax = op.ymax if op.ymax > 0 else 1.0

    def points(series):
        n = len(series)
        if n < 2:
            return []
        return [(i * (w - 1) / (n - 1), base - (base - top) * min(1.0, max(0.0, v / ymax)))
                for i, v in enumerate(series)]

    pa, pb = points(op.a), points(op.b)
    if pa:
        d.polygon(pa + [(pa[-1][0], base), (pa[0][0], base)], fill=_rgb(op.color_a) + (26,))
        d.line(pa, fill=op.color_a, width=int(2 * k), joint="curve")
    if pb:
        _dashed_polyline(d, pb, op.color_b, int(2 * k), 7 * k, 5 * k)
    return img.resize((max(1, int(op.w * scale)), max(1, int(op.h * scale))), Image.LANCZOS)


def _dashed_polyline(d, pts, color, width, dash, gap) -> None:
    """Dashes of a fixed length along a polyline, whatever its point density."""
    period = dash + gap
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length <= 0:
            continue
        pos = 0.0
        while pos < length:
            phase = travelled % period
            if phase < dash:
                step = min(dash - phase, length - pos)
                a, b = pos / length, (pos + step) / length
                d.line([x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, x0 + (x1 - x0) * b, y0 + (y1 - y0) * b],
                       fill=color, width=width)
            else:
                step = min(period - phase, length - pos)
            pos += step
            travelled += step


def render_scene(scene: sc.Scene, scale: float = 1.0, ss: int = SS) -> Image.Image:
    """The whole window, texts included, off screen."""
    img = render_static(scene, scale, ss).convert("RGBA")
    for op in scene.ops:
        if isinstance(op, sc.Bar):
            bar = render_bar(op, scale, ss)
            img.alpha_composite(bar, (int(op.x * scale), int(op.y * scale)))
        elif isinstance(op, sc.Chart):
            img.paste(render_chart(op, scale, ss), (int(op.x * scale), int(op.y * scale)))
    d = ImageDraw.Draw(img)
    for op in scene.ops:
        if isinstance(op, sc.Text):
            f = font(int(round(op.size * scale)), op.weight, op.font)
            wdt = f.getlength(op.s)
            x = op.x * scale - (wdt if op.anchor == "ne" else wdt / 2 if op.anchor == "n" else 0)
            d.text((x, op.y * scale), op.s, font=f, fill=op.color)
    if scene.journal_rect:
        x, y, w, h = scene.journal_rect
        d.rectangle([x * scale, y * scale, (x + w) * scale, (y + h) * scale], outline="#888888")
    return img.convert("RGB")
