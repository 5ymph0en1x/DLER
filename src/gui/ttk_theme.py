"""A ttk theme drawn from the colour tokens of the window.

The Settings dialog needs real input widgets (entries, spin boxes, lists,
check boxes). The stock ttk themes look nothing like the main window, so the
parts that carry the look are replaced by small images rendered with Pillow
from the same tokens, radii and line weights: fields, buttons, check boxes
and arrows. Every image is opaque (its corners are filled with the colour it
sits on), so nothing depends on how Tk composites transparency.

One ttk theme per (colour theme, scale); creating it twice is a no-op.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, List

from PIL import Image, ImageDraw, ImageTk

from .theme import THEMES

SS = 4                                   # supersampling of every element
_KEEP: Dict[str, List[ImageTk.PhotoImage]] = {}      # ttk only keeps the names: hold the images


def theme_id(theme: str, scale: float) -> str:
    return f"dler-{theme}-{int(round(scale * 100))}"


def _key(root, name: str) -> str:
    """A ttk theme belongs to the Tcl interpreter, whichever widget asked."""
    return f"{id(root.tk)}:{name}"


def held_images(root, name: str) -> int:
    """How many images the theme ``name`` holds for the interpreter of ``root``."""
    return len(_KEEP.get(_key(root, name), ()))


# ---------------------------------------------------------------- drawing

def _new(w: int, h: int, ground: str) -> Image.Image:
    return Image.new("RGB", (max(1, w) * SS, max(1, h) * SS), ground)


def _done(img: Image.Image) -> Image.Image:
    return img.resize((img.width // SS, img.height // SS), Image.LANCZOS)


def box(w: int, h: int, r: float, ground: str, fill: str, outline: str = "", lw: float = 1.0) -> Image.Image:
    """A rounded rectangle on ``ground`` (sizes in device pixels)."""
    img = _new(w, h, ground)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=r * SS, fill=fill,
                        outline=outline or None, width=max(1, int(round(lw * SS))) if outline else 0)
    return _done(img)


def check(size: int, gap: int, ground: str, fill: str, outline: str, mark: str = "", lw: float = 1.0) -> Image.Image:
    """A check box of ``size`` px followed by ``gap`` px of ground (the space
    before its label), ticked when ``mark`` is a colour."""
    img = _new(size + gap, size, ground)
    d = ImageDraw.Draw(img)
    s = size * SS
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=s * 0.28, fill=fill, outline=outline or None,
                        width=max(1, int(round(lw * SS))) if outline else 0)
    if mark:
        pts = [(0.27 * s, 0.52 * s), (0.44 * s, 0.69 * s), (0.74 * s, 0.34 * s)]
        w = max(1, int(round(s * 0.11)))
        d.line(pts, fill=mark, width=w, joint="curve")
        for x, y in (pts[0], pts[-1]):
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=mark)
    return _done(img)


def chevron(w: int, h: int, ground: str, color: str, up: bool, weight: float) -> Image.Image:
    img = _new(w, h, ground)
    d = ImageDraw.Draw(img)
    cx, cy = img.width / 2, img.height / 2
    a = min(img.width * 0.26, img.height * 0.52)
    b = a * 0.55
    if up:
        pts = [(cx - a, cy + b / 2), (cx, cy - b / 2), (cx + a, cy + b / 2)]
    else:
        pts = [(cx - a, cy - b / 2), (cx, cy + b / 2), (cx + a, cy - b / 2)]
    lw = max(1, int(round(weight * SS)))
    d.line(pts, fill=color, width=lw, joint="curve")
    for x, y in (pts[0], pts[-1]):
        d.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=color)
    return _done(img)


# ---------------------------------------------------------------- the theme

def install(root, theme: str = "dark", scale: float = 1.0, family: str = "Segoe UI",
            display_family: str = "") -> str:
    """Create (once) and select the ttk theme for ``theme`` at ``scale``.
    Returns the ttk theme name."""
    if theme not in THEMES:
        theme = "dark"
    name = theme_id(theme, scale)
    style = ttk.Style(root)
    if name not in style.theme_names():
        style.theme_create(name, parent="clam")
        style.theme_use(name)
        _define(root, style, THEMES[theme], scale, name, family, display_family or family)
    else:
        style.theme_use(name)
    _popdown_options(root, THEMES[theme], scale, family)
    return name


def _popdown_options(root, t: dict, k: float, family: str) -> None:
    """The list a combobox drops down is a classic Tk listbox: it takes its
    colours from the option database at the time it is created."""
    for option, value in (("background", t["inset"]), ("foreground", t["text"]),
                          ("selectBackground", t["accent"]), ("selectForeground", t["on_accent"]),
                          ("borderWidth", 0), ("highlightThickness", 0), ("activeStyle", "none"),
                          ("font", (family, -max(1, int(round(13 * k)))))):
        root.option_add(f"*TCombobox*Listbox.{option}", value)


def _define(root, style: ttk.Style, t: dict, k: float, name: str, family: str, display_family: str) -> None:
    def px(v: float) -> int:
        return max(1, int(round(v * k)))

    images = _KEEP.setdefault(_key(root, name), [])

    def photo(img: Image.Image) -> ImageTk.PhotoImage:
        p = ImageTk.PhotoImage(img, master=root)
        images.append(p)
        return p

    surface, ground_bg, inset, line = t["surface"], t["bg"], t["inset"], t["line"]
    f13, f13b, f12, f14 = (family, -px(13)), (family, -px(13), "bold"), (family, -px(12)), (family, -px(14))

    style.configure(".", background=surface, foreground=t["text"], font=f13, bordercolor=line,
                    troughcolor=inset, focuscolor=surface, fieldbackground=inset, insertcolor=t["text"],
                    selectbackground=t["accent"], selectforeground=t["on_accent"], lightcolor=surface,
                    darkcolor=surface, relief="flat")

    # -- frames and texts ---------------------------------------------------
    style.configure("TFrame", background=surface)
    style.configure("Bg.TFrame", background=ground_bg)
    style.configure("TLabel", background=surface, foreground=t["text2"], font=f13)
    style.configure("Section.TLabel", background=surface, foreground=t["text"], font=f13b)
    style.configure("Hint.TLabel", background=surface, foreground=t["text3"], font=f12)
    style.configure("Unit.TLabel", background=surface, foreground=t["text3"], font=f12)
    style.configure("Title.TLabel", background=ground_bg, foreground=t["text"],
                    font=(display_family, -px(17), "bold"))
    style.configure("Status.TLabel", background=ground_bg, foreground=t["text3"], font=f12)

    # -- input field: entry, spin box, combo box ------------------------------
    r_field, side = px(8), 2 * px(8) + px(8)
    edge = px(8) + 2
    field = photo(box(side, side, r_field, surface, inset, line, k))
    field_focus = photo(box(side, side, r_field, surface, inset, t["accent"], 1.5 * k))
    field_off = photo(box(side, side, r_field, surface, surface, line, k))
    style.element_create("Dler.field", "image", field, ("disabled", field_off), ("focus", field_focus),
                         border=edge, padding=px(2), sticky="nsew")
    text_area = {"sticky": "nsew"}
    style.layout("TEntry", [("Dler.field", {"sticky": "nsew", "children": [
        ("Entry.padding", {"sticky": "nsew", "children": [("Entry.textarea", text_area)]})]})])
    field_look = dict(padding=(px(8), px(5)), foreground=t["text"], insertcolor=t["text"],
                      selectbackground=t["accent"], selectforeground=t["on_accent"], fieldbackground=inset,
                      background=surface, font=f13)
    style.configure("TEntry", **field_look)
    style.map("TEntry", foreground=[("disabled", t["text3"])])

    arrow_w, half = px(20), px(10)
    up = photo(chevron(arrow_w, half, inset, t["text2"], True, 1.4 * k))
    up_on = photo(chevron(arrow_w, half, inset, t["accent"], True, 1.4 * k))
    down = photo(chevron(arrow_w, half, inset, t["text2"], False, 1.4 * k))
    down_on = photo(chevron(arrow_w, half, inset, t["accent"], False, 1.4 * k))
    # ttk's own bindings recognise the arrows by the end of the element name.
    style.element_create("Dler.uparrow", "image", up, ("pressed", up_on), ("active", up_on), sticky="")
    style.element_create("Dler.downarrow", "image", down, ("pressed", down_on), ("active", down_on), sticky="")
    style.layout("TSpinbox", [("Dler.field", {"sticky": "nsew", "children": [
        ("null", {"side": "right", "sticky": "", "children": [
            ("Dler.uparrow", {"side": "top", "sticky": ""}),
            ("Dler.downarrow", {"side": "bottom", "sticky": ""})]}),
        ("Spinbox.padding", {"sticky": "nsew", "children": [("Spinbox.textarea", text_area)]})]})])
    style.configure("TSpinbox", arrowsize=px(10), **field_look)
    style.map("TSpinbox", foreground=[("disabled", t["text3"])])

    drop = photo(chevron(px(26), px(16), inset, t["text2"], False, 1.5 * k))
    drop_on = photo(chevron(px(26), px(16), inset, t["accent"], False, 1.5 * k))
    style.element_create("DlerCombo.downarrow", "image", drop, ("pressed", drop_on), ("active", drop_on), sticky="")
    style.layout("TCombobox", [("Dler.field", {"sticky": "nsew", "children": [
        ("DlerCombo.downarrow", {"side": "right", "sticky": ""}),
        ("Combobox.padding", {"sticky": "nsew", "children": [("Combobox.textarea", text_area)]})]})])
    style.configure("TCombobox", **field_look)
    style.map("TCombobox",
              fieldbackground=[("readonly", inset)], foreground=[("disabled", t["text3"])],
              selectbackground=[("readonly", inset)], selectforeground=[("readonly", t["text"])])

    # the list a combo box drops down: a hairline around it, like the cards
    style.configure("ComboboxPopdownFrame", background=inset, bordercolor=line, lightcolor=inset,
                    darkcolor=inset, relief="solid", borderwidth=1, padding=px(3))

    # -- check box -----------------------------------------------------------
    size, gap = px(18), px(10)
    off = photo(check(size, gap, surface, inset, line, "", k))
    off_hot = photo(check(size, gap, surface, inset, t["text3"], "", k))
    off_focus = photo(check(size, gap, surface, inset, t["accent"], "", 1.5 * k))
    on = photo(check(size, gap, surface, t["accent"], "", t["on_accent"], k))
    on_focus = photo(check(size, gap, surface, t["accent"], t["text"], t["on_accent"], 1.5 * k))
    off_dis = photo(check(size, gap, surface, surface, line, "", k))
    on_dis = photo(check(size, gap, surface, line, "", t["text3"], k))
    style.element_create("Dler.check", "image", off,
                         ("disabled", "selected", on_dis), ("disabled", off_dis),
                         ("selected", "focus", on_focus), ("selected", on),
                         ("focus", off_focus), ("active", off_hot), sticky="")
    style.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nsew", "children": [
        ("Dler.check", {"side": "left", "sticky": ""}),
        ("Checkbutton.label", {"side": "left", "sticky": "nsew"})]})])
    style.configure("TCheckbutton", background=surface, foreground=t["text"], font=f13, padding=(0, px(5)))
    style.map("TCheckbutton", background=[("active", surface)], foreground=[("disabled", t["text3"])])

    # -- buttons (same shape as the secondary buttons of the window) ----------
    for prefix, ground in (("Dler", surface), ("DlerBg", ground_bg)):
        r_btn = px(10)
        bside = 2 * r_btn + px(8)
        normal = photo(box(bside, bside, r_btn, ground, surface, line, k))
        hot = photo(box(bside, bside, r_btn, ground, inset, line, k))
        down_img = photo(box(bside, bside, r_btn, ground, inset, t["text3"], k))
        focus = photo(box(bside, bside, r_btn, ground, surface, t["accent"], 1.5 * k))
        style.element_create(f"{prefix}.button", "image", normal, ("pressed", down_img), ("active", hot),
                             ("focus", focus), border=r_btn + 2, padding=0, sticky="nsew")
    for style_name, element, pad, font in (("TButton", "Dler.button", (px(14), px(6)), f13),
                                           ("Bg.TButton", "DlerBg.button", (px(18), px(12)), f14)):
        style.layout(style_name, [(element, {"sticky": "nsew", "children": [
            ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})]})])
        style.configure(style_name, padding=pad, foreground=t["text"], background=surface, font=font,
                        anchor="center")
        style.map(style_name, foreground=[("disabled", t["text3"])])
