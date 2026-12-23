"""游戏角色识别桌面工具。"""
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import gui_theme as ui
from src.utils import resolve_path, PROJECT_ROOT
from src.yolo_models import (
    DEFAULT_MODEL, MODEL_SIZES, PRESETS, configured_model, preset_file, resolve_model, select_model,
)


PAGES = {
    "train": ("模型训练", "layers"),
    "dataset": ("数据集", "data"),
    "predict": ("模型推理", "image"),
    "screen": ("屏幕检测", "screen"),
    "env": ("运行环境", "chip"),
    "cleanup": ("数据清理", "trash"),
}
MODEL = "runs/train/game_char_train/weights/best.pt"
WEIGHTS = [("PyTorch", "*.pt")]
YAML = [("YAML", "*.yaml *.yml")]
CUSTOM_MODEL = "自定义"
SIZE_LABELS = {
    "t": "t · Tiny", "n": "n · Nano", "s": "s · Small", "m": "m · Medium",
    "b": "b · Base", "c": "c · Compact", "l": "l · Large", "e": "e · Extended", "x": "x · XLarge",
}
VIDEOS = [("视频", "*.mp4 *.avi *.mov *.mkv")]
IMAGES = [("图片", "*.jpg *.jpeg *.png *.bmp")]


class RedirectText:
    """后台任务只写队列，由 Tk 主线程批量更新日志。"""
    encoding = "utf-8"

    def __init__(self, log_queue):
        self.log_queue = log_queue

    def write(self, string):
        if string.strip():
            self.log_queue.put(string.rstrip())
        return len(string)

    def flush(self):
        pass

    def isatty(self):
        return False


class App(ttk.Frame):
    def __init__(self, master):
        self.theme = ui.Theme(master)
        self.px = p = self.theme.px
        super().__init__(master, style="Base.TFrame")
        master.title("游戏角色识别 · YOLO")
        sw, sh = master.winfo_screenwidth(), master.winfo_screenheight()
        width, height = min(p(1152), sw - p(48)), min(p(792), sh - p(88))
        master.geometry(f"{width}x{height}+{(sw - width) // 2}+{(sh - height) // 3}")
        master.minsize(min(p(900), width), min(p(580), height))

        self.log_queue = queue.Queue()
        self.events = queue.SimpleQueue()
        self.running = set()
        self.train_stopping = threading.Event()
        self.rust_process = None
        self.screen_stopping = threading.Event()

        os.chdir(str(PROJECT_ROOT))
        self._build_ui()
        self._orig_stdout = sys.stdout
        sys.stdout = RedirectText(self.log_queue)
        print(f"工作目录  {PROJECT_ROOT}")
        print(f"Python {sys.version.split()[0]}  ·  {self.device_name.get()}")
        self._load_train_config()
        self._poll_log_queue()

    def _button(self, parent, text, command, icon=None, kind="Secondary", **kw):
        if icon:
            color = {"Primary": "white", "Danger": "white", "Stop": ui.RED,
                     "Link": ui.ACCENT, "Tool": ui.MUTED}.get(kind, ui.BODY)
            size = 16 if kind in ("Tool", "Link") else 17
            kw["image"] = (self.theme.icon(icon, color, size),
                           "disabled", self.theme.icon(icon, ui.DIM, size))
            kw["compound"] = "left"
            text = "  " + text if text else ""
        return ttk.Button(parent, text=text, command=command, style=kind + ".TButton",
                          cursor="hand2", **kw)

    def _build_ui(self):
        p = self.px
        self.section = tk.StringVar(value="train")
        self.device_name = tk.StringVar()
        self.device_status = tk.StringVar()
        self._build_sidebar()
        ttk.Frame(self, width=1, style="Rule.TFrame").pack(side="left", fill="y")
        main = ttk.Frame(self, style="Base.TFrame", padding=(p(26), p(22), p(26), p(22)))
        main.pack(fill="both", expand=True)
        self.header = ttk.Frame(main, style="Base.TFrame")
        self.header.pack(fill="x", pady=(0, p(18)))
        self._build_log(main)

        # The form gets its natural height, and the log takes any extra space.
        # On short displays only the form scrolls, keeping the actions visible.
        self.canvas = tk.Canvas(main, bg=ui.BG, highlightthickness=0, width=1, height=1)
        self.scroll = ttk.Scrollbar(main, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._scrollbar)
        self.canvas.pack(fill="both", pady=(0, p(16)))
        self.form = ttk.Frame(self.canvas, style="Base.TFrame")
        window = self.canvas.create_window(0, 0, window=self.form, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
        self.form.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=(0, 0, e.width, e.height), height=e.height))
        self.master.bind("<MouseWheel>", self._scroll_form, add="+")
        self.master.bind("<FocusIn>", self._reveal_focus, add="+")
        self.master.bind("<Control-Tab>", lambda e: self._cycle_page(1))
        self.master.bind("<Control-Shift-Tab>", lambda e: self._cycle_page(-1))

        self.pages = {}
        self.headers = {}
        self.status = {}
        self._build_train_tab()
        self._build_dataset_tab()
        self._build_predict_tab()
        self._build_screen_tab()
        self._build_env_tab()
        self._build_cleanup_tab()
        self.task_buttons = {
            "train": (self.train_btn, self.load_config_btn, self.version_combo, *self.model_row.winfo_children()),
            "dataset": (self.ds_prepare_btn, self.ds_check_btn, self.ds_stat_btn, self.ext_btn),
            "predict": (self.pred_btn, self.scan_btn, *self.mode_buttons),
            "screen": (self.scr_start_btn, self.scr_test_btn),
        }
        self._show_page()

    def _build_sidebar(self):
        p, theme = self.px, self.theme
        side = ttk.Frame(self, width=p(196), style="Side.TFrame")
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        brand = ttk.Frame(side, style="Side.TFrame")
        brand.pack(fill="x", padx=p(22), pady=(p(25), p(28)))
        ttk.Label(brand, image=theme.icon("logo", size=40), style="Side.TLabel").pack(
            side="left", padx=(0, p(12)))
        ttk.Label(brand, text="角色识别", font=theme.font(18, "bold"),
                  foreground=ui.TEXT, style="Side.TLabel").pack(anchor="w")
        ttk.Label(brand, text="YOLO", font=theme.font(13, "bold", "Consolas"),
                  foreground=ui.ACCENT, style="Side.TLabel").pack(anchor="w")
        for key, (title, icon) in PAGES.items():
            if key in ("train", "env"):
                ttk.Label(side, text="工作区" if key == "train" else "系统",
                          style="Side.TLabel").pack(anchor="w", padx=p(28),
                                                    pady=(0 if key == "train" else p(24), p(8)))
            images = (theme.icon(icon, ui.MUTED, 20), "selected", theme.icon(icon, ui.ACCENT, 20),
                      "active", theme.icon(icon, ui.TEXT, 20))
            ttk.Radiobutton(side, style="Nav.TRadiobutton", text="   " + title, image=images,
                            compound="left", cursor="hand2", value=key, variable=self.section,
                            command=self._show_page).pack(fill="x", padx=p(12), pady=p(2))

        device = ttk.Frame(side, style="Side.TFrame")
        device.pack(side="bottom", fill="x", padx=p(22), pady=p(22))
        ttk.Frame(device, style="Rule.TFrame", height=1).pack(fill="x", pady=(0, p(16)))
        self.device_label = ttk.Label(device, textvariable=self.device_status, compound="left",
                                      style="Side.TLabel", font=theme.font(13, "bold"))
        self.device_label.pack(anchor="w")
        ttk.Label(device, textvariable=self.device_name, style="Side.TLabel", justify="left",
                  wraplength=p(152), font=theme.font(12)).pack(anchor="w", pady=(p(6), 0))

    def _scrollbar(self, first, last):
        self.scroll.set(first, last)
        if float(last) - float(first) < 0.999:
            # Use the right margin so showing the scrollbar never resizes the fields.
            self.scroll.place(in_=self.canvas, relx=1, x=self.px(6), relheight=1)
        else:
            self.scroll.place_forget()

    def _scroll_form(self, event):
        if str(event.widget).startswith(str(self.canvas)) and not isinstance(event.widget, ttk.Combobox):
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _reveal_focus(self, event):
        widget = event.widget
        if not isinstance(widget, tk.Misc) or not str(widget).startswith(str(self.form)):
            return
        top = widget.winfo_rooty() - self.canvas.winfo_rooty()
        bottom = top + widget.winfo_height() - self.canvas.winfo_height()
        delta = min(top, 0) or max(bottom, 0)
        if delta:
            self.canvas.yview_moveto((self.canvas.canvasy(0) + delta) / self.form.winfo_height())

    def _cycle_page(self, step):
        keys = list(PAGES)
        self.section.set(keys[(keys.index(self.section.get()) + step) % len(keys)])
        self._show_page()
        return "break"

    def _show_page(self):
        key = self.section.get()
        if self.pages[key].winfo_manager():
            return
        for widget in self.header.pack_slaves() + self.form.pack_slaves():
            widget.pack_forget()
        self.headers[key].pack(fill="x")
        self.pages[key].pack(fill="x")
        self.canvas.yview_moveto(0)

    def _page(self, key):
        heading = self.headers[key] = ttk.Frame(self.header, style="Base.TFrame")
        ttk.Label(heading, text=PAGES[key][0], style="Title.TLabel").pack(side="left")
        if key not in ("cleanup", "env"):
            self.status[key] = ttk.Label(heading, background=ui.BG, compound="left",
                                         font=self.theme.font(13))
            self.status[key].pack(side="left", padx=self.px(14))
            self._status(key, "就绪")
        actions = ttk.Frame(heading, style="Base.TFrame")
        actions.pack(side="right")
        page = self.pages[key] = ttk.Frame(self.form, style="Base.TFrame")
        return page, actions

    def _status(self, key, label, color=ui.GREEN):
        self.status[key].configure(text=" " + label, foreground=color,
                                   image=self.theme.icon("dot", color, 12))

    def _card(self, page, title, icon):
        p = self.px
        card = ttk.Frame(page, style="Card.TFrame", padding=(p(20), p(16), p(20), p(20)))
        card.pack(fill="x", pady=(p(16) if page.pack_slaves() else 0, 0))
        head = ttk.Frame(card)
        head.pack(fill="x", pady=(0, p(14)))
        ttk.Label(head, text="  " + title, style="Section.TLabel", compound="left",
                  image=self.theme.icon(icon, ui.ACCENT, 19)).pack(side="left")
        body = ttk.Frame(card)
        body.pack(fill="x")
        return body, head

    def _entry(self, parent, variable):
        return ttk.Entry(parent, textvariable=variable, width=1, font=self.theme.font())

    def _row(self, parent, text):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(self.px(10) if parent.pack_slaves() else 0, 0))
        ttk.Label(row, text=text, width=10).pack(side="left", padx=(0, self.px(8)))
        return row

    def _path_row(self, parent, label, variable, types=None):
        row = self._row(parent, label)

        def browse():
            if types:
                self._browse_file(variable, "选择" + label, types)
            else:
                self._browse_dir(variable)

        self._entry(row, variable).pack(side="left", fill="x", expand=True)
        self._button(row, "浏览", browse, "folder").pack(side="left", padx=(self.px(10), 0))
        return row

    def _fields(self, parent, fields, columns):
        """Equally sized columns, with the YAML key or unit beside each caption."""
        p = self.px
        group = ttk.Frame(parent)
        group.pack(fill="x", pady=(p(14) if parent.pack_slaves() else 0, 0))
        for col in range(columns):
            group.columnconfigure(col, weight=1, uniform="field")
        for i, (text, hint, variable) in enumerate(fields):
            row, col = divmod(i, columns)
            cell = ttk.Frame(group)
            cell.grid(row=row, column=col, sticky="ew", pady=(p(14) if row else 0, 0),
                      padx=(p(8) if col else 0, p(8) if col != columns - 1 else 0))
            caption = ttk.Frame(cell)
            caption.pack(fill="x", pady=(0, p(6)))
            ttk.Label(caption, text=text).pack(side="left")
            ttk.Label(caption, text=hint, style="Key.TLabel").pack(side="left", padx=(p(7), 0))
            self._entry(cell, variable).pack(fill="x")

    def _build_train_tab(self):
        p = self.px
        page, actions = self._page("train")
        self.train_stop_btn = self._button(actions, "停止", self._stop_training, "stop", "Stop",
                                           state=tk.DISABLED)
        self.train_stop_btn.pack(side="left", padx=(0, self.px(10)))
        self.train_btn = self._button(actions, "开始训练", self._start_training, "play", "Primary")
        self.train_btn.pack(side="left")

        files, head = self._card(page, "模型与数据", "folder")
        self.load_config_btn = self._button(head, "加载配置", self._load_train_config, "download", "Link")
        self.load_config_btn.pack(side="right")
        self.model_hint = ttk.Label(head, style="Hint.TLabel")
        self.model_hint.pack(side="left", padx=p(16))
        self.train_model_var = tk.StringVar(value=DEFAULT_MODEL)
        self.train_config_var = tk.StringVar(value="config/train_config.yaml")
        self.train_data_var = tk.StringVar(value="data/dataset.yaml")

        choices = self._row(files, "YOLO 版本")
        self.version_combo = ttk.Combobox(choices, values=(*MODEL_SIZES, CUSTOM_MODEL),
                                          state="readonly", width=12, font=self.theme.font())
        self.version_combo.pack(side="left")
        ttk.Label(choices, text="模型规模").pack(side="left", padx=(p(22), p(10)))
        self.size_combo = ttk.Combobox(choices, state="readonly", width=13, font=self.theme.font())
        self.size_combo.pack(side="left")
        self.pretrained = tk.BooleanVar(value=True)
        self.pretrained_btn = ttk.Checkbutton(choices, text="使用预训练权重", variable=self.pretrained,
                                               cursor="hand2", command=self._choose_preset)
        self.pretrained_btn.pack(side="left", padx=(p(20), 0))
        for combo in (self.version_combo, self.size_combo):
            combo.bind("<<ComboboxSelected>>", self._choose_preset)
        self.custom_model = MODEL if resolve_path(MODEL).is_file() else ""
        self.model_row = self._path_row(files, "模型文件", self.train_model_var,
                                        [("YOLO 模型", "*.pt *.yaml *.yml"), *WEIGHTS, *YAML])
        self.train_model_var.trace_add("write", self._sync_train_model)
        self._sync_train_model()
        self._path_row(files, "训练配置", self.train_config_var, YAML)
        self._path_row(files, "数据配置", self.train_data_var, YAML)

        body, _ = self._card(page, "训练参数", "sliders")
        params = [
            ("训练轮数", "epochs", "300"), ("批次大小", "batch", "8"),
            ("图像尺寸", "imgsz", "1280"), ("早停轮数", "patience", "30"),
            ("初始学习率", "lr0", "0.001"), ("末轮学习率比", "lrf", "0.01"),
            ("训练设备", "device", "0"), ("加载进程", "workers", "4"),
        ]
        self.train_param_vars = {key: tk.StringVar(value=value) for _, key, value in params}
        self._fields(body, [(label, key, self.train_param_vars[key]) for label, key, _ in params], 4)

    def _choose_preset(self, event=None):
        version = self.version_combo.get()
        if version == CUSTOM_MODEL:
            self.train_model_var.set(self.custom_model)
            return
        sizes = MODEL_SIZES[version]
        size = self.size_combo.get().partition(" · ")[0]
        if size not in SIZE_LABELS or size not in sizes:
            size = sizes[0]
        self.train_model_var.set(preset_file(version, size, self.pretrained.get()))

    def _sync_train_model(self, *_):
        """从模型文件反推选项。加载配置、手动编辑和浏览文件都保留原始路径。"""
        name = self.train_model_var.get().strip()
        preset = PRESETS.get(Path(name).name)
        if preset:
            version, size, pretrained = preset
            self.version_combo.set(version)
            self.size_combo.configure(values=[SIZE_LABELS[key] for key in MODEL_SIZES[version]])
            self.size_combo.set(SIZE_LABELS[size])
            self.pretrained.set(pretrained)
        else:
            self.custom_model = name
            self.version_combo.set(CUSTOM_MODEL)
            self.size_combo.configure(values=())
            self.size_combo.set("—")
            if name:
                self.pretrained.set(name.lower().endswith(".pt"))
        enabled = preset and "train" not in self.running
        self.size_combo.configure(state="readonly" if enabled else "disabled")
        self.pretrained_btn.state(["!disabled" if enabled else "disabled"])

        try:
            path = resolve_model(name)
        except ValueError:
            hint, color = "请选择 .pt 或 .yaml 模型", ui.AMBER
        except OSError:
            hint, color = "找不到模型文件", ui.AMBER
        else:
            if not self.pretrained.get():
                hint, color = "从头训练", ui.MUTED
            elif Path(path).is_file():
                hint, color = "本地权重", ui.GREEN
            else:
                hint, color = "首次训练时下载权重", ui.AMBER
        self.model_hint.configure(text=hint, foreground=color)

    def _build_dataset_tab(self):
        page, actions = self._page("dataset")
        self.ds_prepare_btn = self._button(actions, "划分数据集", self._prepare_dataset, "data", "Primary")
        self.ds_prepare_btn.pack(side="right")
        paths, head = self._card(page, "数据目录", "folder")
        self.ds_stat_btn = self._button(head, "统计信息", self._dataset_stats, "chart", "Link")
        self.ds_stat_btn.pack(side="right")
        self.ds_check_btn = self._button(head, "检查数据集", self._check_dataset, "check", "Link")
        self.ds_check_btn.pack(side="right", padx=self.px(6))
        self.ds_raw_images = tk.StringVar(value="data/raw/images")
        self.ds_raw_labels = tk.StringVar(value="data/raw/labels")
        self.ds_output = tk.StringVar(value="data/dataset")
        self._path_row(paths, "图像目录", self.ds_raw_images)
        self._path_row(paths, "标注目录", self.ds_raw_labels)
        self._path_row(paths, "输出目录", self.ds_output)

        extract, head = self._card(page, "视频抽帧", "video")
        self.ext_btn = self._button(head, "提取帧", self._extract_frames, "download", "Link")
        self.ext_btn.pack(side="right")
        self.ext_video = tk.StringVar()
        self.ext_interval = tk.StringVar(value="1.0")
        self.ext_count = tk.StringVar()
        self.ext_scale = tk.StringVar(value="1.0")
        self._path_row(extract, "视频文件", self.ext_video, VIDEOS)
        self._fields(extract, [("抽帧间隔", "秒", self.ext_interval), ("均匀抽帧", "可选", self.ext_count),
                               ("缩放比例", "", self.ext_scale)], 3)
        ttk.Label(extract, text="填写均匀抽帧数量后将忽略间隔。提取的帧会保存到上方的图像目录。",
                  style="Hint.TLabel").pack(anchor="w", pady=(self.px(12), 0))

    def _build_predict_tab(self):
        p = self.px
        page, actions = self._page("predict")
        self.pred_btn = self._button(actions, "开始推理", self._run_predict, "play", "Primary")
        self.pred_btn.pack(side="right")
        self.pred_model = tk.StringVar(value=MODEL)
        self.pred_mode = tk.StringVar(value="image")
        self.pred_sources = {key: tk.StringVar() for key in ("image", "video", "dir")}
        self.pred_camera = tk.StringVar(value="0")
        self.pred_output = tk.StringVar(value="runs/predict")
        self.pred_conf = tk.StringVar(value="0.25")

        inputs, _ = self._card(page, "模型与输入", "image")
        self._path_row(inputs, "模型权重", self.pred_model, WEIGHTS)
        modes = self._row(inputs, "输入类型")
        self.mode_buttons = []
        for key, text, icon in (("image", "图片", "image"), ("video", "视频", "video"),
                                ("dir", "目录", "folder"), ("webcam", "摄像头", "camera")):
            btn = ttk.Radiobutton(modes, text="  " + text, variable=self.pred_mode, value=key,
                                  command=self._select_input, cursor="hand2", compound="left",
                                  image=(self.theme.icon(icon), "selected", self.theme.icon(icon, ui.ACCENT)),
                                  style="Mode.TRadiobutton")
            btn.pack(side="left", padx=(0, p(8)))
            self.mode_buttons.append(btn)

        self.sources = {}
        for mode, text, types in (("image", "图片文件", IMAGES), ("video", "视频文件", VIDEOS),
                                  ("dir", "输入目录", None)):
            self.sources[mode] = self._path_row(inputs, text, self.pred_sources[mode], types)
        camera = self.sources["webcam"] = self._row(inputs, "摄像头 ID")
        camera_id = self._entry(camera, self.pred_camera)
        camera_id.configure(width=10)
        camera_id.pack(side="left")
        self.scan_btn = self._button(camera, "扫描摄像头", self._scan_cameras, "refresh")
        self.scan_btn.pack(side="left", padx=p(10))
        ttk.Label(camera, text="按 Q 退出预览", style="Hint.TLabel").pack(side="left")

        options, _ = self._card(page, "推理设置", "sliders")
        conf = self._row(options, "置信度")
        entry = self._entry(conf, self.pred_conf)
        entry.configure(width=10)
        entry.pack(side="left")
        ttk.Label(conf, text="取值 0 到 1，数值越高，保留的检测框越少。",
                  style="Hint.TLabel").pack(side="left", padx=p(14))
        self.output_row = self._path_row(options, "输出目录", self.pred_output)
        self.pred_progress = ttk.Progressbar(options, mode="indeterminate")
        self._select_input()

    def _select_input(self):
        mode = self.pred_mode.get()
        for source in self.sources.values():
            source.pack_forget()
        self.sources[mode].pack(fill="x", pady=(self.px(10), 0))
        if mode == "webcam":
            self.output_row.pack_forget()
        else:
            self.output_row.pack(fill="x", pady=(self.px(10), 0))

    def _build_screen_tab(self):
        p = self.px
        page, actions = self._page("screen")
        self.scr_test_btn = self._button(actions, "绘框自检", lambda: self._start_screen(test_overlay=True),
                                         "scan", "Action")
        self.scr_stop_btn = self._button(actions, "停止", self._stop_screen, "stop", "Stop",
                                         state=tk.DISABLED)
        self.scr_stop_btn.pack(side="left", padx=p(10))
        self.scr_start_btn = self._button(actions, "开始检测", self._start_screen, "play", "Primary")
        self.scr_start_btn.pack(side="left")

        engine, _ = self._card(page, "模型与引擎", "chip")
        self.scr_model = tk.StringVar(value=MODEL)
        self._path_row(engine, "模型权重", self.scr_model, [("YOLO", "*.pt *.onnx")])
        self.scr_engines = {}
        rust_ready = False
        if resolve_path("scripts/rust_screen.py").is_file():
            from scripts.rust_screen import EXE

            self.scr_engines.update({
                "Rust · 自动测速": "auto", "Rust · TensorRT RTX": "rtx",
                "Rust · DirectML": "dml", "Rust · CPU": "cpu",
            })
            rust_ready = EXE.is_file()
        self.scr_engines["Python · 原版"] = "python"
        default_engine = next(iter(self.scr_engines)) if rust_ready else "Python · 原版"
        self.scr_engine = tk.StringVar(value=default_engine)
        row = self._row(engine, "检测引擎")
        self.engine_combo = ttk.Combobox(row, textvariable=self.scr_engine, values=list(self.scr_engines),
                                         font=self.theme.font(), state="readonly", width=21)
        self.engine_combo.pack(side="left")
        self.scr_scale = tk.StringVar(value="0.5")
        self.scr_imgsz = tk.StringVar(value="704")
        size_label = ttk.Label(row)
        size_label.pack(side="left", padx=(p(22), p(10)))
        size_entry = self._entry(row, self.scr_imgsz)
        size_entry.configure(width=9)
        size_entry.pack(side="left")
        self.scr_window_var = tk.BooleanVar(value=False)
        window = ttk.Checkbutton(engine, text="使用独立预览窗口", variable=self.scr_window_var,
                                 cursor="hand2")

        body, _ = self._card(page, "检测参数", "sliders")
        self.scr_conf = tk.StringVar(value="0.25")
        self.scr_iou = tk.StringVar(value="0.45")
        self.scr_monitor = tk.StringVar(value="1")
        self.scr_fps = tk.StringVar(value="0" if rust_ready else "30")
        self._fields(body, [("置信度", "conf", self.scr_conf), ("重叠阈值", "IoU", self.scr_iou),
                            ("屏幕编号", "", self.scr_monitor), ("帧率上限", "0 不限", self.scr_fps)], 4)
        ttk.Frame(body, height=1, style="Rule.TFrame").pack(fill="x", pady=p(16))
        hint = ttk.Label(body, style="Hint.TLabel", justify="left")
        hint.pack(anchor="w")

        def change_engine(*_):
            if self.scr_engines[self.scr_engine.get()] == "python":
                size_label.config(text="截图缩放")
                size_entry.config(textvariable=self.scr_scale)
                window.pack(anchor="w", pady=(p(14), 0))
                self.scr_test_btn.pack_forget()
                hint.config(text="按 Esc 退出检测。透明覆盖层支持鼠标穿透。")
            else:
                size_label.config(text="输入长边 (px)")
                size_entry.config(textvariable=self.scr_imgsz)
                window.pack_forget()
                self.scr_test_btn.pack(side="left", before=self.scr_stop_btn)
                hint.config(text="按 F8 暂停或继续，按 F10 退出。透明检测框支持鼠标穿透。\n"
                                 "绘框自检会在指定屏幕中央显示 5 秒绿框，无需加载模型。")

        self.scr_engine.trace_add("write", change_engine)
        change_engine()

    def _build_env_tab(self):
        page, actions = self._page("env")
        self._button(actions, "刷新环境", self._check_env, "refresh", "Primary").pack(side="right")
        self.env_values = {}
        for title, icon, names in [
            ("硬件加速", "chip", ["CUDA 可用", "CUDA 版本", "GPU", "GPU 数量"]),
            ("软件版本", "layers", ["Python", "PyTorch", "Ultralytics", "OpenCV"]),
        ]:
            body, _ = self._card(page, title, icon)
            for i, name in enumerate(names):
                if i:
                    ttk.Frame(body, height=1, style="Rule.TFrame").pack(fill="x", pady=self.px(9))
                line = ttk.Frame(body)
                line.pack(fill="x")
                ttk.Label(line, text=name, width=18, foreground=ui.MUTED).pack(side="left")
                value = self.env_values[name] = tk.StringVar()
                ttk.Label(line, textvariable=value, foreground=ui.TEXT).pack(side="left")
        self._check_env()

    def _check_env(self):
        from importlib.metadata import PackageNotFoundError, version
        import cv2
        import torch

        try:
            ultralytics = version("ultralytics")
        except PackageNotFoundError:
            ultralytics = "未安装"
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        try:
            gpu = torch.cuda.get_device_name(0) if count else "无可用 CUDA 设备"
        except (RuntimeError, AssertionError):
            gpu, count = "无法读取 GPU 信息", 0
        cuda = count > 0
        values = {"Python": sys.version.split()[0], "PyTorch": torch.__version__,
                  "Ultralytics": ultralytics, "OpenCV": cv2.__version__,
                  "CUDA 可用": "是" if cuda else "否", "CUDA 版本": torch.version.cuda or "—",
                  "GPU": gpu, "GPU 数量": count}
        for key, value in values.items():
            self.env_values[key].set(value)
        self.device_name.set(gpu if cuda else "CPU")
        self.device_status.set(f"  CUDA {torch.version.cuda} 可用" if cuda else "  CUDA 不可用")
        color = ui.GREEN if cuda else ui.MUTED
        self.device_label.configure(image=self.theme.icon("dot", color, 12), foreground=color)

    def _build_cleanup_tab(self):
        page, actions = self._page("cleanup")
        self._button(actions, "清理所选", self._run_cleanup, "trash", "Danger").pack(side="right")
        self._button(actions, "预览清单", lambda: self._run_cleanup(dry=True), "scan", "Action").pack(
            side="right", padx=self.px(10))
        self.clean_runs = tk.BooleanVar(value=True)
        self.clean_dataset = tk.BooleanVar(value=False)
        self.clean_raw = tk.BooleanVar(value=False)
        body, _ = self._card(page, "选择清理范围", "folder")
        for i, (var, label, path, note) in enumerate([
            (self.clean_runs, "运行结果", "runs/", "包含训练权重、日志和推理结果"),
            (self.clean_dataset, "划分后的数据集", "data/dataset/", "训练集、验证集和测试集的图片与标注"),
            (self.clean_raw, "原始数据", "data/raw/", "原始图片与标注，删除后无法恢复"),
        ]):
            if i:
                ttk.Frame(body, height=1, style="Rule.TFrame").pack(fill="x", pady=self.px(16))
            row = ttk.Frame(body)
            row.pack(fill="x")
            ttk.Checkbutton(row, text=label, variable=var, cursor="hand2",
                            style="Danger.TCheckbutton" if var is self.clean_raw else "TCheckbutton").pack(side="left")
            ttk.Label(row, text=path, style="Key.TLabel").pack(side="right")
            ttk.Label(body, text=note, style="Hint.TLabel").pack(anchor="w", padx=self.px(24),
                                                                 pady=(self.px(6), 0))
        ttk.Label(body, text="清理会直接删除文件。可先在运行日志中预览清单，再确认清理。",
                  foreground=ui.AMBER).pack(anchor="w", pady=(self.px(24), 0))

    def _build_log(self, main):
        p = self.px
        self.log_panel = ttk.Frame(main, style="Card.TFrame", padding=(p(18), p(11)))
        self.log_panel.pack(side="bottom", fill="both", expand=True)
        bar = ttk.Frame(self.log_panel)
        bar.pack(fill="x")
        ttk.Label(bar, text="  运行日志", style="Section.TLabel", compound="left",
                  image=self.theme.icon("terminal", ui.ACCENT, 19)).pack(side="left")
        self.fold_btn = self._button(bar, "", self._toggle_log, "down", "Tool")
        self.fold_btn.pack(side="right")
        self._button(bar, "清空", self._clear_log, "trash", "Tool").pack(side="right")
        self.copy_btn = self._button(bar, "复制", self._copy_log, "copy", "Tool")
        self.copy_btn.pack(side="right")
        self.auto_scroll = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="自动滚动", variable=self.auto_scroll, cursor="hand2",
                        command=lambda: self.auto_scroll.get() and self.log_text.see("end"),
                        style="TCheckbutton").pack(side="right", padx=p(12))

        self.log_body = ttk.Frame(self.log_panel)
        self.log_body.pack(fill="both", expand=True)
        ttk.Frame(self.log_body, height=1, style="Rule.TFrame").pack(fill="x", pady=(p(10), p(8)))
        self.log_text = tk.Text(
            self.log_body, width=1, height=1, bg=ui.PANEL, fg=ui.BODY,
            font=self.theme.font(14, family="Consolas"), spacing1=p(3), spacing3=p(3),
            highlightthickness=0, relief="flat", borderwidth=0, wrap="word",
            selectbackground=ui.PURPLE, selectforeground="white", state="disabled",
        )
        scrollbar = ttk.Scrollbar(self.log_body, command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        for tag, color in {"time": ui.DIM, "info": "#8bb5fa", "warn": ui.AMBER,
                           "error": ui.RED, "ok": ui.GREEN, "cmd": ui.ACCENT}.items():
            self.log_text.tag_configure(tag, foreground=color)

    def _toggle_log(self):
        expand = not self.log_body.winfo_manager()
        if expand:
            self.log_body.pack(fill="both", expand=True)
            if self.auto_scroll.get():
                self.log_text.see("end")
        else:
            self.log_body.pack_forget()
        self.log_panel.pack_configure(expand=expand)
        self.fold_btn.configure(image=self.theme.icon("down" if expand else "up", ui.MUTED, 16))

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _copy_log(self):
        self.clipboard_clear()
        self.clipboard_append(self.log_text.get("1.0", "end-1c"))
        self.copy_btn.configure(text="  已复制")
        self.after(1400, lambda: self.copy_btn.configure(text="  复制"))

    def _poll_log_queue(self):
        while not self.events.empty():
            callback, args = self.events.get_nowait()
            callback(*args)
        # Bound both the work per tick and the amount of retained Text data.
        lines = []
        while len(lines) < 200:
            try:
                lines.extend(self.log_queue.get_nowait().splitlines())
            except queue.Empty:
                break
        if lines:
            log = self.log_text
            log.configure(state="normal")
            stamp = time.strftime("%H:%M:%S  ")
            for line in lines:
                if not line.strip():
                    continue
                match = re.match(r"\s*\[(OK|WARN(?:ING)?|ERROR|INFO|CMD)]\s*", line)
                level = match[1].replace("WARNING", "WARN") if match else "INFO"
                msg = line[match.end():] if match else line
                log.insert("end", stamp, "time", f"{level:<7}", level.lower(), msg + "\n", "")
            excess = int(log.index("end-1c").split(".")[0]) - 5001
            if excess > 0:
                log.delete("1.0", f"{excess + 1}.0")
            log.configure(state="disabled")
            if self.auto_scroll.get():
                log.see("end")
        self._poll_timer = self.after(100, self._poll_log_queue)

    def destroy(self):
        self.after_cancel(self._poll_timer)
        sys.stdout = self._orig_stdout
        super().destroy()

    # ── 后台任务 ──────────────────────────────────────────────

    def _set_busy(self, key, busy):
        for btn in self.task_buttons[key]:
            btn.state(["disabled" if busy else "!disabled"])
        if key == "train":
            self.train_stop_btn.config(state="normal" if busy else "disabled")
            self._sync_train_model()
        elif key == "screen":
            self.scr_stop_btn.config(state="normal" if busy else "disabled")
            self.engine_combo.config(state="disabled" if busy else "readonly")
        elif key == "predict":
            if busy:
                self.pred_progress.pack(fill="x", pady=(self.px(12), 0))
                self.pred_progress.start(20)
            else:
                self.pred_progress.stop()
                self.pred_progress.pack_forget()

    def _start_task(self, key, action, work, *args):
        """Take input snapshots before starting a worker. Only Tk handles UI events."""
        if key in self.running:
            return
        self.running.add(key)
        self._set_busy(key, True)
        self._status(key, action + "中", ui.ACCENT)

        def run():
            try:
                status = work(*args) or "已完成"
                color = ui.GREEN
            except Exception as exc:
                status, color = action + "失败", ui.RED
                print(f"[ERROR] {status}，{exc}")
            self.events.put((self._finish_task, (key, status, color)))

        threading.Thread(target=run, name=key, daemon=True).start()

    def _finish_task(self, key, status, color):
        self.running.remove(key)
        self._set_busy(key, False)
        self._status(key, status, color)

    def _load_train_config(self):
        from src.utils import load_config

        cfg_path = resolve_path(self.train_config_var.get())
        try:
            config = load_config(cfg_path)
            if not isinstance(config, dict):
                raise ValueError("请选择有效的 YAML 训练配置")
            model = configured_model(config)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            print(f"[ERROR] 读取配置失败，{exc}")
            return
        for key, var in self.train_param_vars.items():
            if key in config:
                var.set(str(config[key]))
        self.train_model_var.set(model)
        if "data" in config:
            self.train_data_var.set(config["data"])
        print(f"[OK] 已加载配置 {cfg_path}")

    def _start_training(self):
        if "train" in self.running:
            return
        self.train_stopping.clear()
        params = {key: var.get().strip() for key, var in self.train_param_vars.items()}
        self._start_task("train", "训练", self._train_worker, resolve_path(self.train_config_var.get()),
                         self.train_model_var.get().strip(), self.train_data_var.get(), params)

    def _train_worker(self, config_path, model, data, params):
        from src.train import train
        from src.utils import load_config

        config = load_config(config_path) or {}
        resolve_model(model)
        if model != configured_model(config):
            select_model(config, model)
        config["data"] = data
        for key, val in params.items():
            if key == "device":
                val = int(val) if val.isdigit() else val
            elif key in ("lr0", "lrf"):
                val = float(val)
            else:
                val = int(val)
            config[key] = val
        if not resolve_path(data).is_file():
            raise FileNotFoundError(f"找不到数据配置 {data}")
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)

        print(f"开始训练  {model}  ·  {data}")
        print(f"epochs {config['epochs']}  ·  batch {config['batch']}  ·  imgsz {config['imgsz']}")

        def epoch_end(trainer):
            if self.train_stopping.is_set():
                trainer.stop = True
            else:
                progress = f"训练中  {trainer.epoch + 1}/{trainer.epochs}"
                self.events.put((self._status, ("train", progress, ui.ACCENT)))

        train(str(config_path), on_epoch_end=epoch_end)
        if self.train_stopping.is_set():
            print("[OK] 训练已停止")
            return "已停止"
        print("[OK] 训练完成")

    def _stop_training(self):
        self.train_stopping.set()
        self.train_stop_btn.config(state="disabled")
        self._status("train", "正在停止", ui.AMBER)
        print("[WARN] 已请求停止训练，正在等待当前轮次结束。")

    def _prepare_dataset(self):
        self._start_task("dataset", "划分", self._run_script, "scripts/prepare_data.py", [
            "--raw_images", str(resolve_path(self.ds_raw_images.get())),
            "--raw_labels", str(resolve_path(self.ds_raw_labels.get())),
            "--output", str(resolve_path(self.ds_output.get())),
        ])

    def _check_dataset(self):
        self._start_task("dataset", "检查", self._run_script, "scripts/prepare_data.py", [
            "--output", str(resolve_path(self.ds_output.get())), "--check_only",
        ])

    def _dataset_stats(self):
        self._start_task("dataset", "统计", self._dataset_stats_worker, self.ds_output.get())

    @staticmethod
    def _class_names():
        ds_path = resolve_path("data/dataset.yaml")
        if not ds_path.is_file():
            return {}
        with ds_path.open(encoding="utf-8") as f:
            names = (yaml.safe_load(f) or {}).get("names", {})
        if isinstance(names, list):
            return dict(enumerate(names))
        return {int(k): v for k, v in names.items()}

    def _dataset_stats_worker(self, output):
        from src.dataset import GameCharacterDataset

        ds = GameCharacterDataset(str(resolve_path(output)), self._class_names())
        ds.print_statistics()

    def _extract_frames(self):
        if not self.ext_video.get() or not resolve_path(self.ext_video.get()).is_file():
            print("[WARN] 请先选择视频文件")
            return
        count = self.ext_count.get().strip()
        self._start_task("dataset", "抽帧", self._run_script, "scripts/extract_frames.py", [
            "--video", self.ext_video.get(),
            "--output", str(resolve_path(self.ds_raw_images.get())),
            "--scale", self.ext_scale.get(),
        ] + (["--count", count] if count else ["--interval", self.ext_interval.get()]))

    def _scan_cameras(self):
        self._start_task("predict", "扫描", self._scan_worker)

    def _scan_worker(self):
        import cv2

        print("正在扫描可用摄像头…")
        found = []
        for i in range(10):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            try:
                if cap.isOpened() and cap.read()[0]:
                    found.append(i)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f"[OK] 摄像头 {i}  ·  {w} × {h}")
            finally:
                cap.release()
        if not found:
            print("[WARN] 未检测到可用摄像头，请确认摄像头已连接")
            return "未找到摄像头"
        self.events.put((self.pred_camera.set, (str(found[0]),)))
        print(f"已选择摄像头 {found[0]}")

    def _run_predict(self):
        mode = self.pred_mode.get()
        if mode == "webcam":
            camera = self.pred_camera.get().strip() or "0"
            if not camera.isdecimal():
                print("[WARN] 请输入数字摄像头 ID")
                return
            source = int(camera)
        else:
            var = self.pred_sources[mode]
            if not var.get().strip():
                if mode == "dir":
                    self._browse_dir(var)
                elif mode == "image":
                    self._browse_file(var, "选择图片", IMAGES)
                else:
                    self._browse_file(var, "选择视频", VIDEOS)
                if not var.get().strip():
                    return
            path = resolve_path(var.get().strip())
            if not (path.is_dir() if mode == "dir" else path.is_file()):
                print(f"[WARN] 请检查输入路径 {path}")
                return
            source = str(path)
        output = resolve_path(self.pred_output.get().strip() or "runs/predict")
        self._start_task("predict", "推理", self._predict_worker, source, resolve_path(self.pred_model.get()),
                         self.pred_conf.get(), output)

    @staticmethod
    def _predict_worker(source, model_path, conf, output):
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到模型 {model_path}")
        conf = float(conf or 0.25)
        if not 0 <= conf <= 1:
            raise ValueError("置信度应介于 0 和 1 之间")
        from ultralytics import YOLO
        import cv2

        model = YOLO(str(model_path))
        if isinstance(source, int):
            print(f"启动摄像头 {source}，按 Q 退出预览")
            cap = cv2.VideoCapture(source)
            try:
                if not cap.isOpened():
                    raise RuntimeError(f"无法打开摄像头 {source}")
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    results = model(frame, conf=conf, verbose=False)
                    cv2.imshow("Camera - Press Q to quit", results[0].plot())
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            finally:
                cap.release()
                cv2.destroyAllWindows()
        else:
            results = model.predict(source=source, conf=conf, save=True, project=str(output.parent),
                                    name=output.name or ".", exist_ok=True, stream=True)
            saved = None
            for result in results:
                saved = result.save_dir
            if saved is None:
                raise RuntimeError("没有找到可推理的图像或视频")
            print(f"[OK] 推理完成，结果保存在 {saved}")

    def _start_screen(self, test_overlay=False):
        if "screen" in self.running:
            return
        self.screen_stopping.clear()
        device = self.scr_engines[self.scr_engine.get()]
        model = self.scr_model.get()
        conf, iou = self.scr_conf.get(), self.scr_iou.get()
        monitor, fps = self.scr_monitor.get(), self.scr_fps.get()
        if device == "python":
            self._start_task("screen", "检测", self._screen_worker, model, conf, iou, monitor, fps,
                             self.scr_scale.get(), self.scr_window_var.get())
        else:
            self._start_task("screen", "自检" if test_overlay else "检测", self._rust_screen_worker,
                             test_overlay, model, conf, iou, monitor, fps, device, self.scr_imgsz.get())

    def _rust_screen_worker(self, test_overlay, *args):
        from scripts.rust_screen import launch

        print("正在启动绘框自检…" if test_overlay else "正在启动 Rust 屏幕检测…")
        try:
            with launch(*args, gui=True, test_overlay=test_overlay) as process:
                self.rust_process = process
                if self.screen_stopping.is_set():
                    process.stdin.close()
                for line in process.stdout:
                    self.log_queue.put(line.rstrip())
                status = process.wait()
                if status:
                    raise RuntimeError(f"Rust 检测程序退出，状态码 {status}")
        finally:
            self.rust_process = None
        return "已停止" if self.screen_stopping.is_set() else "已结束"

    def _screen_worker(self, model, conf, iou, monitor, fps, scale, window):
        from src.screen_detect import ScreenDetector

        detector = ScreenDetector(
            model_path=str(resolve_path(model)), conf=float(conf or 0.25), iou=float(iou or 0.45),
            monitor=int(monitor or 1), capture_scale=float(scale or 0.5), target_fps=int(fps or 30),
            class_names=self._class_names(), overlay=not window,
        )
        if not self.screen_stopping.is_set():
            detector.run(stop_event=self.screen_stopping)
        return "已停止"

    def _stop_screen(self):
        self.screen_stopping.set()
        self._status("screen", "正在停止", ui.AMBER)
        self.scr_stop_btn.config(state="disabled")
        process = self.rust_process
        if process and not process.stdin.closed:
            process.stdin.close()

    def _run_cleanup(self, dry=False):
        import shutil
        targets = []

        if self.clean_runs.get():
            targets.append(("runs/", "运行结果（含训练权重）"))
        if self.clean_dataset.get():
            targets.append(("data/dataset/images/", "数据集图像"))
            targets.append(("data/dataset/labels/", "数据集标注"))
        if self.clean_raw.get():
            targets.append(("data/raw/images/", "原始图像"))
            targets.append(("data/raw/labels/", "原始标注"))

        if not self.log_body.winfo_manager():
            self._toggle_log()
        if not targets:
            print("[WARN] 未选择清理目标")
            return

        print(f"\n{'[预览] ' if dry else ''}清理以下内容:")
        for path, desc in targets:
            print(f"  - {path} ({desc})")

        if dry:
            print("[预览模式] 未实际删除")
            return

        listing = "\n".join(f"{desc}  ·  {path}" for path, desc in targets)
        if not messagebox.askyesno("确认清理", f"以下内容将永久删除，确认继续吗？\n\n{listing}",
                                   icon="warning", default="no"):
            return

        base = PROJECT_ROOT
        for path, _desc in targets:
            full = base / path
            if full.exists():
                for item in full.iterdir():
                    if item.name == ".gitkeep":
                        continue
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
        print("[OK] 清理完成")

    # ── 辅助函数 ──────────────────────────────────────────────

    @staticmethod
    def _run_script(script_path, args):
        import subprocess

        cmd = [sys.executable, "-u", str(resolve_path(script_path))] + args
        print(f"[CMD] {subprocess.list2cmdline(cmd)}")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONLEGACYWINDOWSFSENCODING="0")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=env, cwd=PROJECT_ROOT) as proc:
            for line in proc.stdout:
                print(line.rstrip())
            if proc.wait():
                raise RuntimeError(f"脚本退出，状态码 {proc.returncode}")

    def _browse_file(self, var, title, filetypes):
        path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        if path:
            var.set(str(Path(path)))

    def _browse_dir(self, var):
        path = filedialog.askdirectory(title="选择目录")
        if path:
            var.set(str(Path(path)))


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    app = App(master=root)
    app.pack(fill=tk.BOTH, expand=True)
    if sys.platform == "win32":
        # Windows 10+ can match the native title bar to the dark workspace.
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        dark = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
    root.mainloop()


if __name__ == "__main__":
    main()
