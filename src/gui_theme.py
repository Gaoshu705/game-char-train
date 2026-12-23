"""Shared ttk styles and scalable icons for the desktop app."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk


BG = "#101117"
SIDE = "#16171f"
PANEL = "#1b1d27"
FIELD = "#13151e"
EDGE = "#2c2e3c"
LINE = "#36394a"
TEXT = "#f2f3fa"
BODY = "#c8cbdb"
MUTED = "#969cb2"
DIM = "#747b94"
ACCENT = "#b3a1ff"
PURPLE = "#7955ea"
ACTIVE = "#30294d"
GREEN = "#5cdbb1"
RED = "#ff818f"
AMBER = "#f5bb73"


# Each stroke uses a 24 x 24 view box. Drawing at startup avoids relying on
# platform-specific symbol fonts or external icon files.
STROKES = {
    "layers": [(12, 3, 22, 8, 12, 13, 2, 8, 12, 3),
               (2, 12, 12, 17, 22, 12), (2, 16, 12, 21, 22, 16)],
    "data": [(3, 6, 3, 18), (21, 6, 21, 18)],
    "image": [(3, 18, 9, 12, 13, 16, 16, 13, 21, 18)],
    "screen": [(8, 21, 16, 21), (12, 17, 12, 21)],
    "chip": [(v, 2, v, 5) for v in (9, 15)] + [(v, 19, v, 22) for v in (9, 15)]
            + [(2, v, 5, v) for v in (9, 15)] + [(19, v, 22, v) for v in (9, 15)],
    "trash": [(3, 6, 21, 6), (6, 6, 7, 21, 17, 21, 18, 6),
              (9, 6, 9, 3, 15, 3, 15, 6), (10, 10, 10, 17), (14, 10, 14, 17)],
    "folder": [(2, 18, 2, 5, 9, 5, 12, 8, 20, 8, 20, 11),
               (2, 19, 5, 11, 22, 11, 19, 19, 2, 19)],
    "sliders": [(3, 7, 6, 7), (12, 7, 21, 7), (3, 17, 12, 17), (18, 17, 21, 17)],
    "download": [(12, 3, 12, 15), (7, 10, 12, 15, 17, 10), (4, 15, 4, 20, 20, 20, 20, 15)],
    "terminal": [(4, 5, 11, 12, 4, 19), (13, 19, 21, 19)],
    "copy": [(6, 16, 3, 16, 3, 3, 16, 3, 16, 6)],
    "up": [(5, 15, 12, 8, 19, 15)],
    "down": [(5, 9, 12, 16, 19, 9)],
    "check": [(4, 12, 10, 18, 20, 6)],
    "chart": [(4, 20, 4, 11), (12, 20, 12, 4), (20, 20, 20, 8)],
    "video": [(15, 10, 22, 6, 22, 18, 15, 14)],
    "refresh": [(3, 4, 3, 10, 9, 10), (21, 20, 21, 14, 15, 14)],
    "camera": [(2, 20, 2, 7, 7, 7, 9, 4, 15, 4, 17, 7, 22, 7, 22, 20, 2, 20)],
    "scan": [(3, 9, 3, 3, 9, 3), (15, 3, 21, 3, 21, 9),
             (21, 15, 21, 21, 15, 21), (9, 21, 3, 21, 3, 15)],
}


class Theme:
    def __init__(self, root):
        # Keep all dimensions in logical pixels, including on scaled displays.
        self.scale = round(root.winfo_fpixels("1i") / 96, 2)
        self.images = {}
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self._styles(root)

    def px(self, n):
        return round(n * self.scale)

    def font(self, size=14, weight="normal", family="Microsoft YaHei UI"):
        return family, -self.px(size), weight

    def icon(self, name, color=BODY, size=18):
        key = (name, color, size)
        if key in self.images:
            return self.images[key]
        im = Image.new("RGBA", (96, 96))
        draw = ImageDraw.Draw(im)
        width = 8 if size <= 16 else 7

        def xy(points):
            return tuple(v * 4 for v in points)

        if name == "logo":
            draw.rounded_rectangle((0, 0, 95, 95), 24, fill=PURPLE)
            draw.ellipse(xy((9, 9, 15, 15)), fill="white")
            name, color = "scan", "white"
        for stroke in STROKES.get(name, ()):
            draw.line(xy(stroke), color, width, joint="curve")
        if name == "data":
            draw.ellipse(xy((3, 3, 21, 9)), outline=color, width=width)
            for top in (8, 14):
                draw.arc(xy((3, top, 21, top + 7)), 0, 180, color, width)
        if name == "refresh":
            for start in (15, 195):
                draw.arc(xy((3, 3, 21, 21)), start, start + 145, color, width)
        boxes = {
            "image": [(2, 3, 22, 21)], "screen": [(2, 3, 22, 18)],
            "chip": [(4, 4, 20, 20), (9, 9, 15, 15)], "video": [(2, 5, 16, 19)],
            "copy": [(8, 8, 22, 22)],
        }
        for box in boxes.get(name, ()):
            draw.rounded_rectangle(xy(box), 9, outline=color, width=width)
        circles = {"image": [(13, 7, 17, 11)], "camera": [(8, 9, 16, 17)],
                   "sliders": [(6, 4, 12, 10), (12, 14, 18, 20)], "scan": [(9, 9, 15, 15)]}
        for circle in circles.get(name, ()):
            draw.ellipse(xy(circle), outline=color, width=width)
        if name == "play":
            draw.polygon(xy((6, 3, 21, 12, 6, 21)), color)
        elif name == "stop":
            draw.rounded_rectangle(xy((5, 5, 19, 19)), 8, fill=color)
        elif name == "dot":
            draw.ellipse(xy((5, 5, 19, 19)), fill=color)

        side = self.px(size)
        self.images[key] = ImageTk.PhotoImage(im.resize((side, side), Image.Resampling.LANCZOS))
        return self.images[key]

    def _tile(self, fill, outline=None, radius=7, checked=False):
        """ttk repeats the center, so use large tiles for full-width panels."""
        key = (fill, outline, radius, checked)
        if key not in self.images:
            size = {4: (16, 16), 12: (320, 176)}.get(radius, (176, 60))
            w, h = map(self.px, size)
            im = Image.new("RGBA", (w * 4, h * 4))
            draw = ImageDraw.Draw(im)
            draw.rounded_rectangle((0, 0, im.width - 1, im.height - 1), self.px(radius) * 4,
                                   fill, outline, width=4 * self.px(1))
            if checked:
                draw.line([self.px(v) for v in (14, 31, 27, 44, 50, 20)], "white", 7 * self.px(1))
            self.images[key] = ImageTk.PhotoImage(im.resize((w, h), Image.Resampling.LANCZOS))
        return self.images[key]

    def _styles(self, root):
        s, p, tile = self.style, self.px, self._tile
        root.configure(background=BG)
        root.iconphoto(True, self.icon("logo", size=32))
        s.configure(".", background=PANEL, foreground=BODY, font=self.font(),
                    selectbackground=PURPLE, selectforeground="white", borderwidth=0)
        s.map(".", background=[])
        s.configure("Base.TFrame", background=BG)
        s.configure("Side.TFrame", background=SIDE)
        s.configure("Rule.TFrame", background=EDGE)
        s.configure("Title.TLabel", background=BG, foreground=TEXT, font=self.font(24, "bold"))
        s.configure("Section.TLabel", foreground=TEXT, font=self.font(16, "bold"))
        s.configure("Hint.TLabel", foreground=MUTED, font=self.font(13))
        s.configure("Key.TLabel", foreground=MUTED, font=self.font(13, family="Consolas"))
        s.configure("Side.TLabel", background=SIDE, foreground=MUTED, font=self.font(13))
        s.element_create("panel", "image", tile(PANEL, EDGE, 12), border=p(13), padding=0,
                         width=1, height=1)
        s.layout("Card.TFrame", [("panel", {"sticky": "nsew"})])
        s.configure("Card.TFrame", background=BG)

        def button(style, fill, hover, pressed, fg=BODY, edge=None, pad=(14, 7), size=14,
                   bold=False, selected=None, bg=PANEL):
            element = style + ".surface"
            states = [("disabled", tile("#1d1f29", EDGE))]
            if selected:
                states += [("selected", "focus", tile(selected, ACCENT)), ("selected", tile(selected))]
            states += [("pressed", tile(pressed)), ("focus", tile(hover, ACCENT)),
                       ("active", tile(hover, edge))]
            s.element_create(element, "image", tile(fill, edge), *states, border=p(8), padding=0,
                             width=1, height=1)
            s.layout(style, [(element, {"sticky": "nsew", "children": [
                ("Button.padding", {"sticky": "nsew", "children": [("Button.label", {"sticky": "nsew"})]})
            ]})])
            s.configure(style, background=bg, foreground=fg, width=0, anchor="center",
                        font=self.font(size, "bold" if bold else "normal"),
                        padding=tuple(map(p, pad)), relief="flat")
            s.map(style, background=[("disabled", bg), ("!disabled", bg)],
                  foreground=[("disabled", MUTED), ("selected", ACCENT), ("active", TEXT)])

        button("Primary.TButton", PURPLE, "#8b6cf5", "#6541cd", "white", pad=(19, 10), bold=True, bg=BG)
        button("Stop.TButton", "#40242f", "#603040", "#502632", RED, pad=(16, 10), bg=BG)
        button("Danger.TButton", "#bc3f58", "#d74e65", "#ac314c", "white", pad=(18, 10), bold=True, bg=BG)
        button("Secondary.TButton", "#292c3a", "#34384a", "#252734", TEXT, LINE, pad=(14, 8))
        button("Action.TButton", "#292c3a", "#34384a", "#252734", TEXT, LINE, pad=(14, 10), bg=BG)
        button("Link.TButton", PANEL, "#302a48", "#262339", ACCENT, pad=(9, 4), size=13)
        button("Tool.TButton", PANEL, "#2b2e3d", "#252734", MUTED, pad=(8, 4), size=13)
        button("Nav.TRadiobutton", SIDE, "#222430", "#20212c", BODY,
               pad=(16, 11), size=15, selected=ACTIVE, bg=SIDE)
        s.configure("Nav.TRadiobutton", anchor="w")
        button("Mode.TRadiobutton", FIELD, "#292c3a", "#20212c", BODY, LINE, selected=ACTIVE)

        s.element_create("input", "image", tile(FIELD, LINE), ("focus", tile(FIELD, ACCENT)),
                         ("active", tile(FIELD, "#53566d")), border=p(8), padding=0, width=1, height=1)
        s.element_create("chevron", "image", self.icon("down", MUTED, 16))
        for kind in ("Entry", "Combobox"):
            children = [(kind + ".textarea", {"sticky": "nsew"})]
            if kind == "Combobox":
                children.insert(0, ("chevron", {"side": "right", "sticky": ""}))
            s.layout("T" + kind, [("input", {"sticky": "nsew", "children": [
                (kind + ".padding", {"sticky": "nsew", "children": children})
            ]})])
            s.configure("T" + kind, foreground=TEXT, fieldbackground=FIELD, insertcolor=TEXT,
                        padding=(p(12), p(8)), insertwidth=p(1))
        s.map("TCombobox", background=[("readonly", PANEL), ("disabled", PANEL)],
              fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", TEXT)])
        for opt, value in (("background", FIELD), ("foreground", TEXT), ("selectBackground", PURPLE),
                           ("selectForeground", "white"), ("font", self.font())):
            root.option_add("*TCombobox*Listbox." + opt, value)

        s.element_create("tick", "image", tile(FIELD, "#555a70", 4),
                         ("selected", "focus", tile(PURPLE, TEXT, 4, True)),
                         ("selected", tile(PURPLE, None, 4, True)),
                         ("focus", tile(FIELD, ACCENT, 4)), ("active", tile(FIELD, ACCENT, 4)))
        s.layout("TCheckbutton", [("tick", {"side": "left", "sticky": ""}),
                                 ("Checkbutton.padding", {"side": "left", "children": [
                                     ("Checkbutton.label", {"sticky": "w"})]})])
        s.configure("TCheckbutton", background=PANEL, padding=(p(8), 0, 0, 0))
        s.map("TCheckbutton", foreground=[("active", TEXT)])
        s.configure("Danger.TCheckbutton", foreground=RED)
        s.configure("Vertical.TScrollbar", troughcolor=PANEL, background=LINE, bordercolor=PANEL,
                    lightcolor=LINE, darkcolor=LINE, arrowsize=p(9), gripcount=0)
        s.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns",
                 "children": [("Vertical.Scrollbar.thumb", {"sticky": "nsew"})]})])
        s.map("Vertical.TScrollbar", background=[("active", DIM), ("pressed", DIM)])
        s.configure("Horizontal.TProgressbar", background=PURPLE, troughcolor=FIELD, bordercolor=FIELD,
                    lightcolor=PURPLE, darkcolor=PURPLE, thickness=p(4))
