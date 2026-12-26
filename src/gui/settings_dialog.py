"""The Settings dialog, in the look and the language of the main window.

Same colours, radii, fonts and spacing as the window (``ttk_theme`` draws the
input widgets from the theme tokens), the same segmented control as the theme
switch for its sections, and every text from ``i18n``.

Saving is automatic, with three rules that keep it honest:

* a box that is ticked or a list choice is saved a moment later; a field that
  is TYPED in (a path, an address, a number) is saved when it is left, on
  Enter, or when the dialog closes, never on a half-typed value: settings are
  applied at once (a watch folder starts watching what it is given);
* a field that is empty or not a number keeps the value it had; a value that
  was not touched is never rewritten, whatever the limits of its field;
* closing saves what is pending.

When the screen is too small for the tallest section (150 % scaling on a
1080p screen), the form scrolls inside its card instead of leaving the
window's lower part off screen.
"""
from __future__ import annotations

import logging
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, ttk
from typing import Callable, List, Tuple

from PIL import ImageTk

from . import draw, i18n, scene as sc, ttk_theme, winchrome
from .theme import THEMES

logger = logging.getLogger(__name__)

try:
    from .system_tray import set_autostart
    HAS_SYSTEM_TRAY = True
except ImportError:                                   # pystray not installed
    HAS_SYSTEM_TRAY = False
    set_autostart = None

TABS: Tuple[str, ...] = ("server", "download", "perf", "pp", "auto", "system")
BODY_W = 600                 # logical width of the form area
MARGIN = 24
PAD = 22
_UI = ("Segoe UI Variable Text", "Segoe UI", "Arial")
_DISPLAY = ("Segoe UI Variable Display", "Segoe UI", "Arial")


class Segmented(tk.Canvas):
    """The segmented control of the main window's theme switch, as a widget:
    one rounded track, the chosen segment raised on it. Click, or Left/Right.

    Attributes carry the ``_sg_`` prefix: Tkinter widgets already use short
    private names (``_w`` is the Tk path of the widget)."""

    def __init__(self, master, items: List[Tuple[str, str]], on_select: Callable[[str], None],
                 theme: dict, scale: float, family: str, selected: str = ""):
        self._sg_theme, self._sg_scale, self._sg_items, self._sg_on_select = theme, scale, list(items), on_select
        size = -max(1, int(round(13 * scale)))
        self._sg_font = tkfont.Font(root=master, family=family, size=size)
        self._sg_bold = tkfont.Font(root=master, family=family, size=size, weight="bold")
        self._sg_widths = [max(self._sg_font.measure(lbl), self._sg_bold.measure(lbl)) / scale + 26
                           for _key, lbl in items]
        self._sg_w, self._sg_h = sum(self._sg_widths) + 6, 44
        super().__init__(master, width=int(round(self._sg_w * scale)), height=int(round(self._sg_h * scale)),
                         highlightthickness=0, bd=0, bg=theme["bg"], takefocus=1, cursor="hand2")
        self._sg_img = None
        self._sg_focused = False
        self.selected = selected if selected in dict(items) else items[0][0]
        self.bind("<Button-1>", self._sg_click)
        self.bind("<Left>", lambda e: self._sg_step(-1))
        self.bind("<Right>", lambda e: self._sg_step(+1))
        self.bind("<FocusIn>", lambda e: self._sg_focus(True))
        self.bind("<FocusOut>", lambda e: self._sg_focus(False))
        self._sg_redraw()

    def select(self, key: str, notify: bool = True) -> None:
        if key not in dict(self._sg_items):
            return
        changed = key != self.selected
        self.selected = key
        self._sg_redraw()
        if notify and changed:
            self._sg_on_select(key)

    def key_at(self, x: float) -> str:
        """Segment under the device-pixel abscissa ``x`` ("" outside)."""
        pos = 3.0
        for (key, _lbl), w in zip(self._sg_items, self._sg_widths):
            if pos <= x / self._sg_scale < pos + w:
                return key
            pos += w
        return ""

    def _sg_click(self, event) -> None:
        self.focus_set()
        key = self.key_at(event.x)
        if key:
            self.select(key)

    def _sg_step(self, by: int):
        keys = [k for k, _ in self._sg_items]
        self.select(keys[(keys.index(self.selected) + by) % len(keys)])
        return "break"

    def _sg_focus(self, on: bool) -> None:
        self._sg_focused = on
        self._sg_redraw()

    def _sg_redraw(self) -> None:
        t, k = self._sg_theme, self._sg_scale
        scene = sc.Scene(int(self._sg_w), self._sg_h, t["bg"])
        scene.ops.append(sc.Rect(0, 0, self._sg_w, self._sg_h, 10, t["inset"],
                                 t["accent"] if self._sg_focused else t["line"]))
        x = 3.0
        for (key, _lbl), w in zip(self._sg_items, self._sg_widths):
            if key == self.selected:
                scene.ops.append(sc.Rect(x, 3, w, self._sg_h - 6, 7, t["surface"], t["line"]))
            x += w
        self._sg_img = ImageTk.PhotoImage(draw.render_static(scene, k), master=self)
        self.delete("all")
        self.create_image(0, 0, anchor="nw", image=self._sg_img)
        x = 3.0
        for (key, lbl), w in zip(self._sg_items, self._sg_widths):
            on = key == self.selected
            self.create_text((x + w / 2) * k, self._sg_h / 2 * k, text=lbl, anchor="center",
                             fill=t["text"] if on else t["text2"], font=self._sg_bold if on else self._sg_font)
            x += w


class SettingsDialog:
    """Settings, in sections. ``show=False`` builds it without displaying it
    (tests); ``modal`` grabs the input like any settings dialog;
    ``max_height`` (logical pixels, 0 = what the screen allows) caps it."""

    def __init__(self, parent, config, on_save: Callable, theme: str = "dark", lang: str = "fr",
                 scale: float = 1.0, modal: bool = True, show: bool = True, max_height: int = 0):
        self._config = config
        self._on_save = on_save
        self._theme_name = theme if theme in THEMES else "dark"
        self._t = THEMES[self._theme_name]
        self._tr = i18n.Translator(lang)
        self._k = scale if scale and scale > 0 else 1.0
        self._max_height = max(0, int(max_height or 0))
        self._tab = TABS[0]
        self._autosave_job = None
        self._dirty = False                     # a typed field changed and is not saved yet
        self._closed = False
        ui = config.ui if config else None
        self._autostart_applied = (bool(getattr(ui, "start_with_windows", False)),
                                   bool(getattr(ui, "start_minimized", False)))

        d = self._dialog = tk.Toplevel(parent)
        d.withdraw()
        d.transient(parent)
        d.resizable(False, False)
        d.protocol("WM_DELETE_WINDOW", self.close)
        d.bind("<Escape>", lambda e: self.close())
        d.bind("<MouseWheel>", self._on_wheel)
        d.bind("<FocusIn>", self._on_focus_in, add="+")
        available = set(tkfont.families(d))
        self._family = next((f for f in _UI if f in available), _UI[-1])
        self._display = next((f for f in _DISPLAY if f in available), _DISPLAY[-1])
        # ttk input widgets take their font from the widget, not from the style.
        self._field_font = (self._family, -self._px(13))
        self._build()

        d.update_idletasks()
        try:
            x = parent.winfo_rootx() + (parent.winfo_width() - d.winfo_reqwidth()) // 2
            y = parent.winfo_rooty() + (parent.winfo_height() - d.winfo_reqheight()) // 2
            d.geometry(f"+{max(0, x)}+{max(0, y - self._px(20))}")
        except tk.TclError:
            pass
        if show:
            try:
                d.attributes("-alpha", 0.0)          # appear with the right title bar, not a flash of the wrong one
                d.deiconify()
                d.wait_visibility()
                winchrome.dark_titlebar(d, self._theme_name == "dark")
            except tk.TclError:
                pass
            finally:
                try:
                    d.attributes("-alpha", 1.0)
                except tk.TclError:
                    pass
            if modal:
                try:
                    d.grab_set()
                except tk.TclError:
                    pass
            d.focus_set()

    # ------------------------------------------------------------------ helpers
    def _px(self, v: float) -> int:
        return max(1, int(round(v * self._k)))

    def t(self, key: str, **kw) -> str:
        return self._tr.t(key, **kw)

    # ------------------------------------------------------------------ construction
    def _build(self) -> None:
        """(Re)create every widget for the current theme and language."""
        d, t, px = self._dialog, self._t, self._px
        for child in d.winfo_children():
            child.destroy()
        self._typed_vars: list = []
        self._dirty = False
        ttk_theme.install(d, self._theme_name, self._k, self._family, self._display)
        d.configure(bg=t["bg"])
        d.title(self.t("set.title"))

        header = ttk.Frame(d, style="Bg.TFrame")
        header.pack(fill="x", padx=px(MARGIN), pady=(px(20), px(14)))
        ttk.Label(header, text=self.t("set.title"), style="Title.TLabel").pack(side="left")
        self._autosave_status_var = tk.StringVar(master=d, value=self.t("set.autosave"))
        self._autosave_status_lbl = ttk.Label(header, textvariable=self._autosave_status_var, style="Status.TLabel")
        self._autosave_status_lbl.pack(side="right", pady=(px(6), 0))

        self._tabs = Segmented(d, [(key, self.t(f"set.tab.{key}")) for key in TABS], self._select_tab,
                               t, self._k, self._family, self._tab)
        self._tabs.pack(anchor="w", padx=px(MARGIN))

        footer = ttk.Frame(d, style="Bg.TFrame")
        footer.pack(side="bottom", fill="x", padx=px(MARGIN), pady=(px(16), px(MARGIN)))
        ttk.Button(footer, text=self.t("set.close"), style="Bg.TButton", command=self.close).pack(side="right")

        self._card = tk.Canvas(d, highlightthickness=0, bd=0, bg=t["bg"], width=1, height=1)
        self._card.pack(padx=px(MARGIN), pady=(px(14), 0))
        self._body = tk.Canvas(self._card, highlightthickness=0, bd=0, bg=t["surface"])
        stack = self._stack = ttk.Frame(self._body)
        stack.columnconfigure(0, minsize=px(BODY_W))
        self._frames = {}
        for key in TABS:
            frame = ttk.Frame(stack)
            frame.grid(row=0, column=0, sticky="new")
            frame.columnconfigure(0, minsize=px(190))
            frame.columnconfigure(1, weight=1)
            getattr(self, f"_create_{key}_tab")(frame)
            self._frames[key] = frame
        d.update_idletasks()
        w, h, pad = max(stack.winfo_reqwidth(), px(BODY_W)), stack.winfo_reqheight(), px(PAD)
        # Everything but the form (title, sections, Close) is fixed; the form
        # gets what is left of the screen and scrolls when that is not enough.
        fixed = d.winfo_reqheight() - 1
        limit = px(self._max_height) if self._max_height else d.winfo_screenheight() - 90
        self._body_w, self._stack_h = w, h
        self._body_h = max(px(160), min(h, limit - fixed - 2 * pad))
        self._card.configure(width=w + 2 * pad, height=self._body_h + 2 * pad)
        self._card_img = ImageTk.PhotoImage(
            ttk_theme.box(w + 2 * pad, self._body_h + 2 * pad, px(14), t["bg"], t["surface"], t["line"], self._k),
            master=d)
        self._card.create_image(0, 0, anchor="nw", image=self._card_img)
        self._card.create_window(pad, pad, anchor="nw", window=self._body, width=w, height=self._body_h)
        self._body.create_window(0, 0, anchor="nw", window=stack, width=w, height=h)
        self._thumb = tk.Frame(self._card, bg=t["text3"], width=px(4))

        # Auto-save. A ticked box or a list choice: saved a moment later. A
        # typed field: only marked, and saved when it is left (see _typed).
        for name, value in list(self.__dict__.items()):
            if not isinstance(value, tk.Variable) or name == "_autosave_status_var":
                continue
            if any(value is v for v in self._typed_vars):
                value.trace_add("write", self._mark_dirty)
            else:
                value.trace_add("write", self._schedule_autosave)
        self._select_tab(self._tab)

    def _select_tab(self, key: str) -> None:
        self._commit()
        self._tab = key if key in self._frames else TABS[0]
        for name, frame in self._frames.items():
            if name == self._tab:
                frame.grid()
            else:
                frame.grid_remove()               # out of the keyboard's way too
        if self._tabs.selected != self._tab:
            self._tabs.select(self._tab, notify=False)
        self._dialog.update_idletasks()
        # Height of what this section shows; the offset is kept here rather than
        # asked of the canvas, which only knows its size once on screen.
        self._view_h = max(self._frames[self._tab].winfo_reqheight(), self._body_h)
        self._body.configure(scrollregion=(0, 0, self._body_w, self._view_h))
        self._scroll_to(0)

    # -- scrolling (only when the screen is too small for the section) -------------
    def scrollable(self) -> bool:
        return self._view_h > self._body_h

    def _scroll_to(self, y: float) -> None:
        self._scroll_y = max(0, min(self._view_h - self._body_h, int(y)))
        self._body.yview_moveto(self._scroll_y / self._view_h if self._view_h else 0.0)
        self._update_thumb()

    def _update_thumb(self) -> None:
        if not self.scrollable():
            self._thumb.place_forget()
            return
        pad = self._px(PAD)
        share = self._body_h / self._view_h
        self._thumb.place(x=pad + self._body_w + self._px(8),
                          y=pad + int(self._scroll_y / self._view_h * self._body_h),
                          width=self._px(4), height=max(self._px(24), int(share * self._body_h)))

    def _on_wheel(self, event=None):
        """Scroll the form. Also bound on spin boxes and lists, where it
        replaces their own reaction to the wheel (changing the value under the
        pointer while scrolling a form is never what was meant)."""
        if not self._closed and self.scrollable():
            step = self._px(60)
            self._scroll_to(self._scroll_y + (-step if getattr(event, "delta", 0) > 0 else step))
        return "break"

    def _on_focus_in(self, event) -> None:
        """Keyboard navigation: bring the field that got the focus into view."""
        try:
            w = event.widget
            if not isinstance(w, tk.Misc) or not str(w).startswith(str(self._stack)) or not self.scrollable():
                return
            top = w.winfo_rooty() - self._stack.winfo_rooty()
            bottom = top + w.winfo_height()
            if top < self._scroll_y:
                self._scroll_to(top - self._px(12))
            elif bottom > self._scroll_y + self._body_h:
                self._scroll_to(bottom + self._px(12) - self._body_h)
        except (tk.TclError, ValueError):
            pass

    # -- form parts ---------------------------------------------------------------
    def _typed(self, var, widget) -> None:
        """``var`` is typed into ``widget``: saved when the field is left or on
        Enter, not while a value is half written."""
        self._typed_vars.append(var)
        widget.bind("<FocusOut>", self._commit, add="+")
        widget.bind("<Return>", self._commit, add="+")

    def _section(self, parent, row: int, key: str) -> int:
        px = self._px
        if row:
            tk.Frame(parent, height=1, bg=self._t["line"]).grid(
                row=row, column=0, columnspan=2, sticky="ew", pady=(px(14), px(14)))
            row += 1
        ttk.Label(parent, text=self.t(key), style="Section.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(0, px(8)))
        return row + 1

    def _label(self, parent, row: int, key: str) -> None:
        ttk.Label(parent, text=self.t(key)).grid(row=row, column=0, sticky="w",
                                                 padx=(0, self._px(16)), pady=self._px(5))

    def _entry(self, parent, row: int, key: str, var, show: str = "") -> int:
        self._label(parent, row, key)
        entry = ttk.Entry(parent, textvariable=var, show=show, font=self._field_font)
        entry.grid(row=row, column=1, sticky="ew", pady=self._px(5))
        self._typed(var, entry)
        return row + 1

    def _spin(self, parent, row: int, key: str, var, lo, hi, unit: str = "", increment=1) -> int:
        self._label(parent, row, key)
        box = ttk.Frame(parent)
        box.grid(row=row, column=1, sticky="w", pady=self._px(5))
        spin = ttk.Spinbox(box, textvariable=var, from_=lo, to=hi, increment=increment, width=8,
                           font=self._field_font, command=self._schedule_autosave)     # arrows: a finished value
        spin.pack(side="left")
        spin.bind("<MouseWheel>", self._on_wheel)
        self._typed(var, spin)
        if unit:
            ttk.Label(box, text=self.t(unit), style="Unit.TLabel").pack(side="left", padx=(self._px(10), 0))
        return row + 1

    def _check(self, parent, row: int, key: str, var) -> int:
        ttk.Checkbutton(parent, text=self.t(key), variable=var).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=self._px(1))
        return row + 1

    def _hint(self, parent, row: int, key: str) -> int:
        ttk.Label(parent, text=self.t(key), style="Hint.TLabel", wraplength=self._px(BODY_W), justify="left").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(self._px(2), self._px(4)))
        return row + 1

    def _folder(self, parent, row: int, key: str, var) -> int:
        self._label(parent, row, key)
        box = ttk.Frame(parent)
        box.grid(row=row, column=1, sticky="ew", pady=self._px(5))
        box.columnconfigure(0, weight=1)
        entry = ttk.Entry(box, textvariable=var, font=self._field_font)
        entry.grid(row=0, column=0, sticky="ew")
        self._typed(var, entry)
        ttk.Button(box, text=self.t("set.browse"), command=lambda: self._browse(var)).grid(
            row=0, column=1, padx=(self._px(8), 0))
        return row + 1

    def _browse(self, var) -> None:
        path = filedialog.askdirectory(parent=self._dialog, initialdir=var.get() or None)
        if path:
            var.set(path)
            self._schedule_autosave()             # a chosen folder is a finished value

    # -- sections -------------------------------------------------------------------
    def _create_server_tab(self, parent) -> None:
        c, d = (self._config.server if self._config else None), self._dialog
        row = self._section(parent, 0, "set.server.section")
        self._host_var = tk.StringVar(master=d, value=c.host if c else "")
        row = self._entry(parent, row, "set.server.host", self._host_var)
        self._port_var = tk.IntVar(master=d, value=c.port if c else 563)
        row = self._spin(parent, row, "set.server.port", self._port_var, 1, 65535)
        self._ssl_var = tk.BooleanVar(master=d, value=c.use_ssl if c else True)
        row = self._check(parent, row, "set.server.ssl", self._ssl_var)

        row = self._section(parent, row, "set.server.account")
        self._user_var = tk.StringVar(master=d, value=c.username if c else "")
        row = self._entry(parent, row, "set.server.user", self._user_var)
        self._pass_var = tk.StringVar(master=d, value=c.password if c else "")
        row = self._entry(parent, row, "set.server.password", self._pass_var, show="•")

        row = self._section(parent, row, "set.server.link")
        self._conn_var = tk.IntVar(master=d, value=c.connections if c else 30)
        row = self._spin(parent, row, "set.server.connections", self._conn_var, 1, 500, "set.server.connections_unit")
        self._timeout_var = tk.IntVar(master=d, value=c.timeout if c else 30)
        self._spin(parent, row, "set.server.timeout", self._timeout_var, 5, 3600, "set.seconds")

    def _create_download_tab(self, parent) -> None:
        from pathlib import Path
        c, d = (self._config.download if self._config else None), self._dialog
        row = self._section(parent, 0, "set.dl.section")
        self._dir_var = tk.StringVar(master=d, value=c.work_dir if c else str(Path.home() / "Downloads" / "dler"))
        row = self._folder(parent, row, "set.dl.folder", self._dir_var)
        row = self._hint(parent, row, "set.dl.folder_hint")
        row = self._section(parent, row, "set.dl.retry_section")
        self._retries_var = tk.IntVar(master=d, value=c.max_retries if c else 3)
        self._spin(parent, row, "set.dl.retries", self._retries_var, 0, 100, "set.dl.per_article")

    def _decimal(self, value) -> str:
        """A number as the user would type it: "0", "1,5" in French."""
        try:
            text = f"{float(value):.2f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            text = "0"
        return text.replace(".", ",") if self._tr.lang == "fr" else text

    def _create_perf_tab(self, parent) -> None:
        c, d = (self._config.turbo if self._config else None), self._dialog
        row = self._section(parent, 0, "set.perf.section")
        row = self._hint(parent, row, "set.perf.intro")
        self._decoder_var = tk.IntVar(master=d, value=c.decoder_threads if c else 0)
        row = self._spin(parent, row, "set.perf.decoder", self._decoder_var, 0, 256, "set.perf.auto")
        self._writer_var = tk.IntVar(master=d, value=c.writer_threads if c else 8)
        row = self._spin(parent, row, "set.perf.writer", self._writer_var, 1, 256, "set.perf.recommended")
        self._pipeline_var = tk.IntVar(master=d, value=c.pipeline_depth if c else 20)
        row = self._spin(parent, row, "set.perf.pipeline", self._pipeline_var, 1, 200, "set.perf.per_connection")

        row = self._section(parent, row, "set.perf.disk_section")
        self._ram_spool_var = tk.BooleanVar(master=d, value=getattr(c, "ram_spool", True) if c else True)
        row = self._check(parent, row, "set.perf.ram_spool", self._ram_spool_var)
        self._ram_buffer_var = tk.StringVar(master=d, value=self._decimal(getattr(c, "ram_buffer_gb", 0.0) if c else 0))
        row = self._spin(parent, row, "set.perf.ram_buffer", self._ram_buffer_var, 0, 256, "set.perf.ram_auto",
                         increment=1)
        self._writethrough_var = tk.BooleanVar(master=d, value=c.write_through if c else False)
        self._check(parent, row, "set.perf.writethrough", self._writethrough_var)

    # historical name of the section (kept for callers and tests)
    _create_performance_tab = _create_perf_tab

    def _create_pp_tab(self, parent) -> None:
        c, d = (self._config.postprocess if self._config else None), self._dialog
        row = self._section(parent, 0, "set.pp.section")
        self._pp_enabled_var = tk.BooleanVar(master=d, value=c.enabled if c else True)
        row = self._check(parent, row, "set.pp.enable", self._pp_enabled_var)
        self._extract_dir_var = tk.StringVar(master=d, value=c.extract_dir if c else "")
        row = self._folder(parent, row, "set.pp.dest", self._extract_dir_var)

        row = self._section(parent, row, "set.pp.par2_section")
        self._par2_verify_var = tk.BooleanVar(master=d, value=c.par2_verify if c else True)
        row = self._check(parent, row, "set.pp.verify", self._par2_verify_var)
        self._par2_repair_var = tk.BooleanVar(master=d, value=c.par2_repair if c else True)
        row = self._check(parent, row, "set.pp.repair", self._par2_repair_var)
        self._par2_threads_var = tk.IntVar(master=d, value=getattr(c, "par2_threads", 0) if c else 0)
        row = self._spin(parent, row, "set.pp.par2_threads", self._par2_threads_var, 0, 256, "set.perf.auto")
        self._par2_memory_var = tk.IntVar(master=d, value=getattr(c, "par2_memory_mb", 0) if c else 0)
        row = self._spin(parent, row, "set.pp.par2_memory", self._par2_memory_var, 0, 65536, "set.pp.par2_memory_unit",
                         increment=64)

        row = self._section(parent, row, "set.pp.extract_section")
        self._auto_extract_var = tk.BooleanVar(master=d, value=c.auto_extract if c else True)
        row = self._check(parent, row, "set.pp.auto_extract", self._auto_extract_var)
        self._cleanup_var = tk.BooleanVar(master=d, value=c.cleanup_after_extract if c else True)
        self._check(parent, row, "set.pp.cleanup", self._cleanup_var)

    _create_postprocess_tab = _create_pp_tab

    def _create_auto_tab(self, parent) -> None:
        cfg, d = self._config, self._dialog
        wf = cfg.watchfolder if cfg else None
        ps = cfg.post_script if cfg else None
        ia = cfg.ingest_api if cfg else None

        row = self._section(parent, 0, "set.auto.watch_section")
        self._wf_enabled_var = tk.BooleanVar(master=d, value=wf.enabled if wf else False)
        row = self._check(parent, row, "set.auto.watch_enable", self._wf_enabled_var)
        self._wf_folder_var = tk.StringVar(master=d, value=wf.folder if wf else "")
        row = self._folder(parent, row, "set.auto.watch_folder", self._wf_folder_var)
        self._wf_interval_var = tk.IntVar(master=d, value=wf.poll_interval_s if wf else 5)
        row = self._spin(parent, row, "set.auto.watch_interval", self._wf_interval_var, 1, 3600, "set.seconds")
        self._wf_autostart_var = tk.BooleanVar(master=d, value=wf.auto_start if wf else True)
        row = self._check(parent, row, "set.auto.watch_autostart", self._wf_autostart_var)

        row = self._section(parent, row, "set.auto.script_section")
        self._ps_enabled_var = tk.BooleanVar(master=d, value=ps.enabled if ps else False)
        row = self._check(parent, row, "set.auto.script_enable", self._ps_enabled_var)
        self._ps_command_var = tk.StringVar(master=d, value=ps.command if ps else "")
        row = self._entry(parent, row, "set.auto.script_command", self._ps_command_var)
        self._ps_timeout_var = tk.IntVar(master=d, value=ps.timeout_s if ps else 300)
        row = self._spin(parent, row, "set.auto.script_timeout", self._ps_timeout_var, 1, 86400, "set.seconds")
        row = self._hint(parent, row, "set.auto.script_env")

        row = self._section(parent, row, "set.auto.api_section")
        self._ia_enabled_var = tk.BooleanVar(master=d, value=ia.enabled if ia else False)
        row = self._check(parent, row, "set.auto.api_enable", self._ia_enabled_var)
        self._ia_port_var = tk.IntVar(master=d, value=ia.port if ia else 8765)
        row = self._spin(parent, row, "set.auto.api_port", self._ia_port_var, 1, 65535)
        self._ia_token_var = tk.StringVar(master=d, value=ia.token if ia else "")
        self._entry(parent, row, "set.auto.api_token", self._ia_token_var, show="*")

    _create_automation_tab = _create_auto_tab

    def _create_system_tab(self, parent) -> None:
        ui = self._config.ui if self._config else None
        d = self._dialog
        row = self._section(parent, 0, "set.sys.lang_section")
        # Language (drop-down): Automatic (Windows) / Français / English
        self._language_choices = i18n.language_choices(self._tr)
        current = getattr(ui, "language", "auto")
        labels = [label for _code, label in self._language_choices]
        self._language_var = tk.StringVar(
            master=d, value=next((label for code, label in self._language_choices if code == current), labels[0]))
        self._label(parent, row, "set.sys.lang")
        combo = ttk.Combobox(parent, textvariable=self._language_var, values=labels, state="readonly", width=26,
                             font=self._field_font)
        combo.grid(row=row, column=1, sticky="w", pady=self._px(5))
        combo.bind("<MouseWheel>", self._on_wheel)
        row += 1

        row = self._section(parent, row, "set.sys.tray_section")
        self._minimize_to_tray_var = tk.BooleanVar(master=d, value=ui.minimize_to_tray if ui else True)
        row = self._check(parent, row, "set.sys.minimize", self._minimize_to_tray_var)
        self._start_minimized_var = tk.BooleanVar(master=d, value=ui.start_minimized if ui else False)
        row = self._check(parent, row, "set.sys.start_minimized", self._start_minimized_var)

        row = self._section(parent, row, "set.sys.startup_section")
        self._start_with_windows_var = tk.BooleanVar(master=d, value=ui.start_with_windows if ui else False)
        row = self._check(parent, row, "set.sys.start_with_windows", self._start_with_windows_var)
        self._hint(parent, row, "set.sys.registry")

    # ------------------------------------------------------------------ saving
    def _raw(self, var) -> str:
        """What the field holds, as text (an IntVar being typed into may hold anything)."""
        try:
            return str(self._dialog.tk.globalgetvar(var._name)).strip()
        except Exception:
            return ""

    def _num(self, var, current, lo, hi, kind=int):
        """The number typed in ``var``, within [lo, hi]. Empty or not a number:
        ``current`` is kept. Unchanged: ``current`` is returned as it is, even
        outside the limits (a value from the configuration file is the
        user's; the dialog never rewrites what was not touched)."""
        raw = self._raw(var).replace(",", ".").replace(" ", "").replace(" ", "")
        try:
            value = kind(raw)
        except (TypeError, ValueError):
            return current
        if value == current:
            return current
        return max(lo, min(hi, value))

    def _save_automation_settings(self) -> None:
        cfg = self._config
        cfg.watchfolder.enabled = self._wf_enabled_var.get()
        cfg.watchfolder.folder = self._wf_folder_var.get()
        cfg.watchfolder.poll_interval_s = self._num(self._wf_interval_var, cfg.watchfolder.poll_interval_s, 1, 3600)
        cfg.watchfolder.auto_start = self._wf_autostart_var.get()
        cfg.post_script.enabled = self._ps_enabled_var.get()
        cfg.post_script.command = self._ps_command_var.get()
        cfg.post_script.timeout_s = self._num(self._ps_timeout_var, cfg.post_script.timeout_s, 1, 86400)
        cfg.ingest_api.host = "127.0.0.1"
        cfg.ingest_api.enabled = self._ia_enabled_var.get()
        cfg.ingest_api.port = self._num(self._ia_port_var, cfg.ingest_api.port, 1, 65535)
        cfg.ingest_api.token = self._ia_token_var.get()

    def _flush_to_config(self) -> None:
        """Copy every widget into self._config (no I/O besides the Windows
        start-up entry, and that one only when it changed)."""
        from ..utils.config import Config
        if self._config is None:
            self._config = Config()
        cfg, num = self._config, self._num

        cfg.server.host = self._host_var.get().strip()
        cfg.server.port = num(self._port_var, cfg.server.port, 1, 65535)
        cfg.server.use_ssl = self._ssl_var.get()
        cfg.server.username = self._user_var.get()
        cfg.server.password = self._pass_var.get()
        cfg.server.connections = num(self._conn_var, cfg.server.connections, 1, 500)
        cfg.server.timeout = num(self._timeout_var, cfg.server.timeout, 5, 3600)

        cfg.download.work_dir = self._dir_var.get().strip()
        cfg.download.max_retries = num(self._retries_var, cfg.download.max_retries, 0, 100)

        cfg.turbo.decoder_threads = num(self._decoder_var, cfg.turbo.decoder_threads, 0, 256)
        cfg.turbo.writer_threads = num(self._writer_var, cfg.turbo.writer_threads, 1, 256)
        cfg.turbo.pipeline_depth = num(self._pipeline_var, cfg.turbo.pipeline_depth, 1, 200)
        cfg.turbo.write_through = self._writethrough_var.get()
        cfg.turbo.ram_spool = self._ram_spool_var.get()
        cfg.turbo.ram_buffer_gb = num(self._ram_buffer_var, float(getattr(cfg.turbo, "ram_buffer_gb", 0.0)),
                                      0.0, 256.0, float)

        cfg.postprocess.enabled = self._pp_enabled_var.get()
        cfg.postprocess.extract_dir = self._extract_dir_var.get()
        cfg.postprocess.par2_verify = self._par2_verify_var.get()
        cfg.postprocess.par2_repair = self._par2_repair_var.get()
        cfg.postprocess.par2_threads = num(self._par2_threads_var, getattr(cfg.postprocess, "par2_threads", 0), 0, 256)
        cfg.postprocess.par2_memory_mb = num(self._par2_memory_var,
                                             getattr(cfg.postprocess, "par2_memory_mb", 0), 0, 65536)
        cfg.postprocess.auto_extract = self._auto_extract_var.get()
        cfg.postprocess.cleanup_after_extract = self._cleanup_var.get()

        self._save_automation_settings()

        self._config.ui.minimize_to_tray = self._minimize_to_tray_var.get()
        picked = self._language_var.get()
        self._config.ui.language = next(
            (code for code, label in self._language_choices if label == picked), "auto")
        cfg.ui.start_minimized = self._start_minimized_var.get()
        cfg.ui.start_with_windows = self._start_with_windows_var.get()

        wanted = (bool(cfg.ui.start_with_windows), bool(cfg.ui.start_minimized))
        if HAS_SYSTEM_TRAY and set_autostart is not None and wanted != self._autostart_applied:
            set_autostart(*wanted)                   # the registry is only written when this changed
            self._autostart_applied = wanted

    def _mark_dirty(self, *_args) -> None:
        self._dirty = True

    def _commit(self, _event=None) -> None:
        """A typed field was left (or Enter pressed): save what was typed."""
        if self._dirty and not self._closed:
            self._schedule_autosave()

    def _schedule_autosave(self, *_args) -> None:
        """Debounce: quick changes become ONE save."""
        if self._closed:
            return
        if self._autosave_job is not None:
            try:
                self._dialog.after_cancel(self._autosave_job)
            except Exception:
                pass
        self._autosave_job = self._dialog.after(600, self._do_autosave)

    def _do_autosave(self) -> None:
        """Save now and apply at once; the dialog follows a language change."""
        self._autosave_job = None
        self._dirty = False
        from ..utils.config import save_config
        from ..core.ingest_api import valid_token
        from ..core.workspace import work_path
        if self._ia_enabled_var.get() and not valid_token(self._ia_token_var.get()):
            self._set_autosave_status(self.t("set.token_required"), self._t["red"])
            return
        try:
            work_path(self._dir_var.get().strip())
        except (ValueError, OSError, RuntimeError):
            self._set_autosave_status(self.t("set.work_invalid"), self._t["red"])
            return
        try:
            self._flush_to_config()
            ok = save_config(self._config)
        except Exception:
            logger.exception("Auto-save crashed")
            self._set_autosave_status(self.t("set.save_error"), self._t["red"])
            return
        logger.info("Auto-save -> %s | ingest_api enabled=%s port=%s token_set=%s", ok,
                    self._config.ingest_api.enabled, self._config.ingest_api.port,
                    bool(self._config.ingest_api.token))
        if not ok:
            self._set_autosave_status(self.t("set.save_failed"), self._t["red"])
            return
        try:
            self._on_save(self._config)
        except Exception:
            logger.exception("Settings not applied")
        lang = i18n.resolve_language(self._config.ui.language, i18n.system_language())
        if lang != self._tr.lang and not self._closed:
            self._tr = i18n.Translator(lang)
            self._build()                            # same values, the other language
        self._set_autosave_status("✓ " + self.t("set.saved"), self._t["accent"])

    def _set_autosave_status(self, text: str, color: str) -> None:
        try:
            self._autosave_status_var.set(text)
            self._autosave_status_lbl.configure(foreground=color)
        except Exception:
            pass

    def close(self) -> None:
        """Close; what is pending (a debounced save, a typed field) is saved first."""
        if self._closed:
            return
        pending = self._autosave_job is not None or self._dirty
        if self._autosave_job is not None:
            try:
                self._dialog.after_cancel(self._autosave_job)
            except Exception:
                pass
        if pending:
            self._do_autosave()
        self._closed = True
        try:
            self._dialog.destroy()
        except tk.TclError:
            pass
