"""The window: a Tk canvas that shows a scene and reports what is clicked.

It knows nothing about downloads. At each refresh it asks for a ``ViewState``,
lets ``scene.build_scene`` lay it out, and applies the result:

* cards, dots and icons: one background image rendered by Pillow, redrawn only
  when it would look different;
* bars and the chart: one small image each, redrawn when its values change;
* texts: native canvas items, updated in place;
* clickable regions: looked up on click, hover (hand cursor, tooltip) and
  keyboard (Tab / Shift+Tab to move, Enter or Space to activate).

A failure while drawing is logged and swallowed: the display must never be
able to break a download.
"""
from __future__ import annotations

import logging
import tkinter as tk
import tkinter.font as tkfont
from typing import Callable, Dict, List, Optional

from PIL import ImageTk

from . import draw, scene as sc
from .i18n import Translator
from .theme import THEMES

logger = logging.getLogger(__name__)

_FAMILIES = {
    "ui": ("Segoe UI Variable Text", "Segoe UI", "Arial"),
    "display": ("Segoe UI Variable Display", "Segoe UI", "Arial"),
    "mono": ("Cascadia Mono", "Consolas", "Courier New"),
}
_ANCHOR = {"nw": "nw", "ne": "ne", "n": "n"}
LOG_LINES = 500


class Window:
    def __init__(self, master, get_state: Callable[[], sc.ViewState], on_action: Callable[[str], None],
                 theme: str = "dark", lang: str = "fr", scale: float = 1.0):
        self.master = master
        self.get_state = get_state
        self.on_action = on_action
        self.theme = theme if theme in THEMES else "dark"
        self.tr = Translator(lang)
        # Display scaling of Windows (1.0 = 100 %): the scene is laid out in
        # logical pixels and everything drawn is multiplied by this factor.
        self.scale = float(scale) if scale and scale > 0 else 1.0
        self._focus = ""
        self._hits: List[sc.Hit] = []
        self._fonts: Dict[tuple, tkfont.Font] = {}
        available = set(tkfont.families(master))
        self._family = {k: next((f for f in v if f in available), v[-1]) for k, v in _FAMILIES.items()}

        self.canvas = tk.Canvas(master, highlightthickness=0, bd=0, takefocus=1,
                                bg=THEMES[self.theme]["bg"])
        self.canvas.pack(fill="both", expand=True)
        self._bg_item = None
        self._bg_key = None
        self._bg_img = None
        self._live: List[list] = []         # [item id, key, PhotoImage]
        self._texts: List[list] = []        # [item id, signature]
        self._errors = 0

        self.log = tk.Text(self.canvas, wrap="none", state="disabled", relief="flat", bd=0,
                           highlightthickness=0, cursor="arrow",
                           font=(self._family["mono"], -max(1, int(round(12 * self.scale)))))
        self._log_item = None
        self._style_log()

        self._tip = None
        self._tip_job = None
        self._tip_id = ""
        self._resize_job = None
        c = self.canvas
        c.bind("<Button-1>", self._on_click)
        c.bind("<Motion>", self._on_motion)
        c.bind("<Leave>", lambda e: self._hide_tip())
        c.bind("<Tab>", lambda e: self._move_focus(+1))
        c.bind("<Shift-Tab>", lambda e: self._move_focus(-1))
        c.bind("<ISO_Left_Tab>", lambda e: self._move_focus(-1))
        c.bind("<Return>", self._activate)
        c.bind("<space>", self._activate)
        c.bind("<Escape>", lambda e: self._set_focus(""))
        c.bind("<Configure>", self._on_resize)

    # ------------------------------------------------------------------ public
    def set_theme(self, theme: str) -> None:
        if theme in THEMES and theme != self.theme:
            self.theme = theme
            self._style_log()
            self.refresh()

    def set_language(self, lang: str) -> None:
        self.tr = Translator(lang)
        self.refresh()

    def append_log(self, stamp: str, message: str, level: str = "info") -> None:
        try:
            t = self.log
            t.configure(state="normal")
            t.insert("end", f"{stamp}  ", "time")
            t.insert("end", f"{message}\n", level if level in ("info", "success", "warning", "error") else "info")
            lines = int(t.index("end-1c").split(".")[0])
            if lines > LOG_LINES:
                t.delete("1.0", f"{lines - LOG_LINES}.0")
            t.see("end")
            t.configure(state="disabled")
        except tk.TclError:
            pass

    def refresh(self) -> None:
        try:
            vs = self.get_state()
            vs.focus = self._focus
            h = self.canvas.winfo_height()
            vs.height = int(h / self.scale) if h > 50 else vs.height
            scene = sc.build_scene(vs, THEMES[self.theme], self.tr, self._measure)
            self._apply(scene)
            self._errors = 0
        except tk.TclError:
            pass                                        # window being destroyed
        except Exception:
            self._errors += 1
            if self._errors <= 3:
                logger.exception("[VIEW] refresh failed")

    # ------------------------------------------------------------------ drawing
    def _font(self, family: str, size: int, weight: str) -> tkfont.Font:
        key = (family, int(round(size * self.scale)), weight)
        f = self._fonts.get(key)
        if f is None:
            f = self._fonts[key] = tkfont.Font(root=self.master, family=self._family.get(family, self._family["ui"]),
                                               size=-key[1], weight="bold" if weight == "bold" else "normal")
        return f

    def _measure(self, s: str, size: int, weight: str = "normal", family: str = "ui") -> float:
        return self._font(family, size, weight).measure(s) / self.scale

    def _apply(self, scene: sc.Scene) -> None:
        c, k = self.canvas, self.scale
        static = [op for op in scene.ops if isinstance(op, (sc.Rect, sc.Dot, sc.Icon))]
        key = (self.theme, k, scene.w, scene.h, repr(static))
        if key != self._bg_key:
            self._bg_key = key
            self._bg_img = ImageTk.PhotoImage(draw.render_static(scene, k), master=self.master)
            if self._bg_item is None:
                self._bg_item = c.create_image(0, 0, anchor="nw", image=self._bg_img, tags=("bg",))
            else:
                c.itemconfigure(self._bg_item, image=self._bg_img)
            c.configure(bg=scene.bg)

        live = [op for op in scene.ops if isinstance(op, (sc.Bar, sc.Chart))]
        for i, op in enumerate(live):
            okey = repr(op)
            if i < len(self._live) and self._live[i][1] == okey:
                continue
            img = draw.render_bar(op, k) if isinstance(op, sc.Bar) else draw.render_chart(op, k)
            photo = ImageTk.PhotoImage(img, master=self.master)
            if i < len(self._live):
                c.itemconfigure(self._live[i][0], image=photo)
                c.coords(self._live[i][0], op.x * k, op.y * k)
                self._live[i][1:] = [okey, photo]
            else:
                item = c.create_image(op.x * k, op.y * k, anchor="nw", image=photo, tags=("live",))
                self._live.append([item, okey, photo])
        for item, _, _ in self._live[len(live):]:
            c.delete(item)
        del self._live[len(live):]

        texts = [op for op in scene.ops if isinstance(op, sc.Text)]
        for i, op in enumerate(texts):
            sig = (op.s, op.color, op.font, op.size, op.weight, op.anchor, op.x, op.y)
            if i < len(self._texts):
                if self._texts[i][1] == sig:
                    continue
                item = self._texts[i][0]
                c.itemconfigure(item, text=op.s, fill=op.color, font=self._font(op.font, op.size, op.weight),
                                anchor=_ANCHOR.get(op.anchor, "nw"))
                c.coords(item, op.x * k, op.y * k)
                self._texts[i][1] = sig
            else:
                item = c.create_text(op.x * k, op.y * k, text=op.s, fill=op.color,
                                     font=self._font(op.font, op.size, op.weight),
                                     anchor=_ANCHOR.get(op.anchor, "nw"), tags=("text",))
                self._texts.append([item, sig])
        for item, _ in self._texts[len(texts):]:
            c.delete(item)
        del self._texts[len(texts):]
        c.tag_lower("bg")
        c.tag_raise("text")

        if scene.journal_rect:
            x, y, w, h = (v * k for v in scene.journal_rect)
            if self._log_item is None:
                self._log_item = c.create_window(x, y, anchor="nw", window=self.log, width=w, height=h)
            else:
                c.coords(self._log_item, x, y)
                c.itemconfigure(self._log_item, width=w, height=h)
        elif self._log_item is not None:
            c.delete(self._log_item)
            self._log_item = None
        self._hits = scene.hits

    def _style_log(self) -> None:
        t = THEMES[self.theme]
        self.log.configure(bg=t["surface"], fg=t["text2"], insertbackground=t["text"],
                           selectbackground=t["accent"], selectforeground=t["on_accent"])
        for tag, color in (("time", t["text3"]), ("info", t["text2"]), ("success", t["accent"]),
                           ("warning", t["amber"]), ("error", t["red"])):
            self.log.tag_configure(tag, foreground=color)

    # ------------------------------------------------------------------ interaction
    def _hit_at(self, event) -> Optional[sc.Hit]:
        x, y = event.x / self.scale, event.y / self.scale
        for hit in reversed(self._hits):
            if hit.x <= x <= hit.x + hit.w and hit.y <= y <= hit.y + hit.h:
                return hit
        return None

    def _fire(self, action: str) -> None:
        try:
            self.on_action(action)
        except Exception:
            logger.exception("[VIEW] action %r failed", action)
        self.refresh()

    def _on_click(self, event):
        self.canvas.focus_set()
        self._hide_tip()
        hit = self._hit_at(event)
        if hit is not None:
            self._focus = ""
            self._fire(hit.id)

    def _on_motion(self, event):
        hit = self._hit_at(event)
        clickable = hit is not None and hit.id not in ("title",)
        self.canvas.configure(cursor="hand2" if clickable else "")
        tip_id = hit.id if hit is not None and hit.tooltip else ""
        if tip_id != self._tip_id:
            self._hide_tip()
            self._tip_id = tip_id
            if tip_id:
                text, rx, ry = hit.tooltip, event.x_root, event.y_root
                self._tip_job = self.canvas.after(600, lambda: self._show_tip(text, rx, ry))

    def _show_tip(self, text: str, x: int, y: int) -> None:
        self._tip_job = None
        try:
            t = THEMES[self.theme]
            tip = tk.Toplevel(self.master)
            tip.wm_overrideredirect(True)
            k = self.scale
            tk.Label(tip, text=text, bg=t["inset"], fg=t["text"], bd=1, relief="solid",
                     padx=int(8 * k), pady=int(4 * k), font=(self._family["ui"], -max(1, int(round(12 * k)))),
                     wraplength=int(560 * k), justify="left").pack()
            tip.wm_geometry(f"+{x + int(12 * k)}+{y + int(18 * k)}")
            self._tip = tip
        except tk.TclError:
            self._tip = None

    def _hide_tip(self) -> None:
        if self._tip_job is not None:
            self.canvas.after_cancel(self._tip_job)
            self._tip_job = None
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None
        self._tip_id = ""

    def _focusable(self) -> List[str]:
        seen, out = set(), []
        for hit in self._hits:
            if hit.id not in seen and hit.id not in ("title", "drop"):
                seen.add(hit.id)
                out.append(hit.id)
        return out

    def _set_focus(self, hit_id: str):
        self._focus = hit_id
        self.refresh()
        return "break"

    def _move_focus(self, step: int):
        ids = self._focusable()
        if not ids:
            return "break"
        i = ids.index(self._focus) + step if self._focus in ids else (0 if step > 0 else -1)
        return self._set_focus(ids[i % len(ids)])

    def _activate(self, event=None):
        if self._focus and self._focus in self._focusable():
            self._fire(self._focus)
        return "break"

    def _on_resize(self, event) -> None:
        if self._resize_job is not None:
            self.canvas.after_cancel(self._resize_job)
        self._resize_job = self.canvas.after(60, self._resized)

    def _resized(self) -> None:
        self._resize_job = None
        self.refresh()
