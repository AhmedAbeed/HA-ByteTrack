"""User-Friendly, Eye-Friendly Native Windows Desktop GUI for HA-ByteTrack.

Features:
  - Calm Soft Warm Light default theme + 1-click Warm Dark theme (Nord-inspired),
    designed for zero eye strain during long viewing and live presentations.
  - Built-in real open-source Demo Video Library (ByteTrack Palace Crowd, Intel
    Street People/Bikes/Cars, Indoor Walking, Traffic Cars, Retail Shoppers,
    and PETS2009 Courtyard) with instant frame-1 preview thumbnails.
  - Plain-English controls ("What to Track", "Speed & Quality", "Compare
    Side-by-Side"), interactive click/drag timeline scrubber, MP4 export,
    high-res screenshots, and a collapsible Technical Settings drawer supporting
    custom trained YOLOX / YOLOv8 / YOLO11 .onnx models.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .baselines import (
    BoTSORTLiteTracker,
    ByteTrackTracker,
    OCSORTTracker,
    SORTTracker,
)
from .detector import COCO_CLASSES, ONNXYOLOXDetector, OpenCVHOGPersonDetector
from .ha_bytetrack import HAByteTrack, HAByteTrackConfig, PRESET_CONFIGS
from .mot_io import draw_tracks_on_frame


DEMO_DIR = Path("data/demo_videos")
DEFAULT_FALLBACK_VIDEO = Path("data/real_demo/vtest.avi")
DEFAULT_MP4_OUT = Path("results/gui_tracked_output.mp4")
SNAPSHOT_DIR = Path("results/snapshots")

# Curated real open-source CV benchmark demo videos (name, path, recommended targets)
DEMO_CATALOG: List[Tuple[str, Path, str]] = [
    ("Palace Crowd (ByteTrack Official)", DEMO_DIR / "palace_crowd.mp4", "People"),
    ("Street: People, Bikes & Cars", DEMO_DIR / "street_people_cars_bikes.mp4", "People + Vehicles"),
    ("Indoor People Walking", DEMO_DIR / "indoor_people_walking.mp4", "People"),
    ("Highway & Parking Cars", DEMO_DIR / "traffic_cars.mp4", "Vehicles Only"),
    ("Retail Store Shoppers", DEMO_DIR / "retail_store_shoppers.mp4", "People"),
    ("PETS2009 Courtyard", DEMO_DIR / "pets2009_courtyard.avi", "People"),
]

TARGET_CLASSES_MAP: Dict[str, Optional[Tuple[int, ...]]] = {
    "People": (0,),
    "People + Vehicles": (0, 1, 2, 3, 5, 7),
    "Vehicles Only": (1, 2, 3, 5, 7),
    "All Objects (80 Classes)": None,
}
TARGET_MODES = list(TARGET_CLASSES_MAP.keys())

QUALITY_PROFILES: Dict[str, Optional[Path]] = {
    "Balanced (Recommended)": Path("data/real_demo/yolox_tiny.onnx"),
    "High Accuracy": Path("data/real_demo/yolox_s.onnx"),
    "Max Speed": Path("data/real_demo/yolox_nano.onnx"),
}
QUALITY_MODES = list(QUALITY_PROFILES.keys())

ALGO_MODES = [
    "HA-ByteTrack (Ours)",
    "ByteTrack",
    "OC-SORT",
    "BoT-SORT-Lite",
    "SORT",
]

PRESET_NAMES = list(PRESET_CONFIGS.keys())

# Eye-friendly, low-glare themes (zero harsh #000000 or pure neon)
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#F4F3EE",          # Warm alabaster / paper
        "card": "#FCFBF8",        # Soft cream-white card
        "border": "#E2DFD7",      # Gentle warm sand border
        "subtle": "#E9E7DF",      # Calm secondary button
        "subtle_hover": "#DDDAD0",
        "fg": "#262A30",          # Soft charcoal ink
        "muted": "#666D77",       # Calm slate secondary text
        "accent": "#2A7B76",      # Calming sage teal
        "accent_hover": "#21635F",
        "accent_fg": "#FFFFFF",
        "green": "#2E8555",
        "amber": "#B97D28",
        "coral": "#C85A5A",
        "stage": "#23272F",       # Soft matte slate video frame
        "toggle_label": "🌙 Warm Dark",
    },
    "dark": {
        "bg": "#1E222A",          # Soft Nord charcoal (no pitch-black glare)
        "card": "#262B35",        # Elevated matte surface
        "border": "#343B48",      # Subtle edge
        "subtle": "#303744",      # Secondary button
        "subtle_hover": "#3D4657",
        "fg": "#E6E9EF",          # Soft off-white text
        "muted": "#9AA3B2",       # Soft cool gray
        "accent": "#4FA8A0",      # Calm sage mint
        "accent_hover": "#3E9189",
        "accent_fg": "#141A1E",
        "green": "#5CB88A",
        "amber": "#E0AC5C",
        "coral": "#DF7373",
        "stage": "#161920",
        "toggle_label": "☀️ Soft Light",
    },
}


class HAByteTrackGUI:
    """Calm, user-friendly Native Windows Desktop Studio for HA-ByteTrack."""

    def __init__(
        self,
        root: tk.Tk,
        initial_input: Optional[str] = None,
        smoke_test_frames: int = 0,
    ) -> None:
        self.root = root
        self.smoke_test_frames = max(0, int(smoke_test_frames))
        self.smoke_test_exit_code = 0
        self._smoke_rendered_frames = 0
        self._theme_name = "light"

        self.root.title("HA-ByteTrack — Smart Object Tracker")
        self.root.geometry("1280x780")
        self.root.minsize(980, 620)

        # Thread synchronization
        self._param_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=2)
        self._poll_after_id: Optional[str] = None
        self._is_running = False
        self._seek_target_pct: Optional[float] = None
        self._is_scrubbing = False

        # Display cache (main thread only)
        self._canvas_w = 920
        self._canvas_h = 600
        self._current_full_bgr: Optional[np.ndarray] = None
        self._current_photo: Optional[ImageTk.PhotoImage] = None
        self._canvas_image_id: Optional[int] = None
        self._canvas_placeholder_id: Optional[int] = None
        self._custom_model_path: Optional[Path] = None

        # Discover available demo videos
        self._demo_map: Dict[str, Tuple[Path, str]] = {}
        for label, path, rec_target in DEMO_CATALOG:
            if path.exists():
                self._demo_map[label] = (path, rec_target)
        if not self._demo_map and DEFAULT_FALLBACK_VIDEO.exists():
            self._demo_map["PETS2009 Courtyard"] = (DEFAULT_FALLBACK_VIDEO, "People")

        # Initial video source
        demo_labels = list(self._demo_map.keys())
        if initial_input is not None:
            default_src = initial_input
            init_demo_lbl = "Custom Source"
            init_target = "People"
        elif demo_labels:
            init_demo_lbl = demo_labels[0]
            default_src = str(self._demo_map[init_demo_lbl][0])
            init_target = self._demo_map[init_demo_lbl][1]
        else:
            init_demo_lbl = "Live Webcam"
            default_src = "0"
            init_target = "People"

        # Friendly Primary State Variables
        self.var_source = tk.StringVar(value=default_src)
        self.var_demo_choice = tk.StringVar(value=init_demo_lbl)
        self.var_source_caption = tk.StringVar(value="")
        self.var_targets = tk.StringVar(value=init_target)
        self.var_quality = tk.StringVar(
            value="Balanced (Recommended)"
            if (QUALITY_PROFILES["Balanced (Recommended)"] and QUALITY_PROFILES["Balanced (Recommended)"].exists())
            else "Max Speed"
        )
        self.var_compare = tk.BooleanVar(value=False)
        self.var_trails = tk.BooleanVar(value=True)
        self.var_smooth_pace = tk.BooleanVar(value=(self.smoke_test_frames == 0))
        self.var_save_mp4 = tk.BooleanVar(value=False)

        # Collapsible Technical Settings
        self._tech_open = False
        self.var_algo = tk.StringVar(value=ALGO_MODES[0])
        init_preset = "Webcam (Close-Up)" if default_src.isdigit() else PRESET_NAMES[0]
        self.var_preset = tk.StringVar(value=init_preset)
        self.var_high_thresh = tk.DoubleVar(value=0.50)
        self.var_single_person = tk.BooleanVar(value=False)
        self.var_use_nsa = tk.BooleanVar(value=True)
        self.var_use_oadt = tk.BooleanVar(value=True)
        self.var_use_ocm_oru = tk.BooleanVar(value=True)
        self.var_use_cmc = tk.BooleanVar(value=not default_src.isdigit())
        self.var_custom_model_lbl = tk.StringVar(value="Using built-in YOLOX")

        # Friendly Top Metrics & Transport Status
        self.var_badge = tk.StringVar(value="● Ready")
        self.var_kpi_in_view = tk.StringVar(value="0")
        self.var_kpi_total = tk.StringVar(value="0")
        self.var_kpi_speed = tk.StringVar(value="—")
        self.var_frame_lbl = tk.StringVar(value="0 / 0")
        self.var_status = tk.StringVar(value="Pick any demo video on the left and press Start Tracking.")
        self.var_progress = tk.DoubleVar(value=0.0)

        self._live_params: Dict[str, Any] = {}
        self._themed_tk_widgets: List[Tuple[str, tk.Widget]] = []

        self._build_layout()
        self._apply_theme(self._theme_name)
        self._refresh_source_caption()
        self._apply_preset(self.var_preset.get())
        self._bind_traces()
        self._sync_live_params()
        self._load_source_preview()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.root.after(15, self._poll_queue)

        if self.smoke_test_frames > 0:
            self.root.after(60, self.start_tracking)

    # ------------------------------------------------------------------
    # Soft, Eye-Friendly Theme Engine
    # ------------------------------------------------------------------
    def _apply_theme(self, name: str) -> None:
        self._theme_name = name
        t = THEMES[name]
        self.root.configure(bg=t["bg"])

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=t["bg"], foreground=t["fg"], font=("Segoe UI", 9))
        style.configure("App.TFrame", background=t["bg"])
        style.configure("Card.TFrame", background=t["card"])
        style.configure("Stage.TFrame", background=t["stage"])

        style.configure("Brand.TLabel", background=t["bg"], foreground=t["fg"], font=("Segoe UI", 13, "bold"))
        style.configure("SubBrand.TLabel", background=t["bg"], foreground=t["muted"], font=("Segoe UI", 9))
        style.configure("SecTitle.TLabel", background=t["card"], foreground=t["muted"], font=("Segoe UI", 8, "bold"))
        style.configure("CardText.TLabel", background=t["card"], foreground=t["fg"], font=("Segoe UI", 9))
        style.configure("CardMuted.TLabel", background=t["card"], foreground=t["muted"], font=("Segoe UI", 8))
        style.configure("Status.TLabel", background=t["bg"], foreground=t["muted"], font=("Segoe UI", 8))

        style.configure("KpiCap.TLabel", background=t["card"], foreground=t["muted"], font=("Segoe UI", 7, "bold"))
        style.configure("KpiVal.TLabel", background=t["card"], foreground=t["fg"], font=("Segoe UI", 11, "bold"))

        style.configure("Soft.TCheckbutton", background=t["card"], foreground=t["fg"], font=("Segoe UI", 9))
        style.map("Soft.TCheckbutton", background=[("active", t["card"])], foreground=[("active", t["fg"])])

        style.configure("Tech.TCheckbutton", background=t["card"], foreground=t["fg"], font=("Segoe UI", 8))
        style.map("Tech.TCheckbutton", background=[("active", t["card"])])

        style.configure(
            "Soft.TCombobox",
            fieldbackground=t["bg"],
            background=t["subtle"],
            foreground=t["fg"],
            arrowcolor=t["muted"],
            bordercolor=t["border"],
            lightcolor=t["border"],
            darkcolor=t["border"],
            padding=5,
        )
        style.map(
            "Soft.TCombobox",
            fieldbackground=[("readonly", t["bg"])],
            selectbackground=[("readonly", t["accent"])],
            selectforeground=[("readonly", t["accent_fg"])],
        )

        style.configure(
            "Primary.TButton",
            background=t["accent"],
            foreground=t["accent_fg"],
            font=("Segoe UI", 9, "bold"),
            padding=(16, 7),
            borderwidth=0,
        )
        style.map("Primary.TButton", background=[("active", t["accent_hover"]), ("disabled", t["subtle"])])

        style.configure(
            "Soft.TButton",
            background=t["subtle"],
            foreground=t["fg"],
            font=("Segoe UI", 9),
            padding=(10, 6),
            borderwidth=0,
        )
        style.map("Soft.TButton", background=[("active", t["subtle_hover"]), ("disabled", t["bg"])])

        style.configure(
            "Link.TButton",
            background=t["bg"],
            foreground=t["muted"],
            font=("Segoe UI", 8, "bold"),
            padding=(2, 4),
            borderwidth=0,
        )
        style.map("Link.TButton", background=[("active", t["bg"])], foreground=[("active", t["accent"])])

        style.configure("Soft.Horizontal.TScale", background=t["bg"], troughcolor=t["subtle"])
        style.configure("Card.Horizontal.TScale", background=t["card"], troughcolor=t["subtle"])

        # Update native tk widgets
        self.canvas.configure(bg=t["stage"])
        self.btn_theme.configure(text=t["toggle_label"])
        for role, widget in self._themed_tk_widgets:
            if role == "border_box":
                widget.configure(bg=t["border"])
            elif role == "badge":
                widget.configure(bg=t["card"])
            elif role == "kpi_accent":
                widget.configure(bg=t["card"], fg=t["accent"])
            elif role == "kpi_green":
                widget.configure(bg=t["card"], fg=t["green"])
            elif role == "brand_dot":
                widget.configure(bg=t["bg"], fg=t["accent"])

        if self._is_running:
            if self._pause_event.is_set():
                self.lbl_badge.configure(fg=t["amber"])
            else:
                self.lbl_badge.configure(fg=t["green"])
        else:
            self.lbl_badge.configure(fg=t["muted"])

    def _toggle_theme(self) -> None:
        self._apply_theme("dark" if self._theme_name == "light" else "light")

    def _make_card(self, parent: tk.Widget, padx: int = 12, pady: int = 10) -> ttk.Frame:
        """Create a soft 1-px bordered flat card that adapts cleanly to both themes."""
        outer = tk.Frame(parent, bd=0, highlightthickness=0)
        outer.pack(fill="x", pady=(0, 8))
        self._themed_tk_widgets.append(("border_box", outer))
        inner = ttk.Frame(outer, style="Card.TFrame", padding=(padx, pady))
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        return inner

    # ------------------------------------------------------------------
    # User-Friendly Layout
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        # 1) Top Header Bar
        header = ttk.Frame(self.root, style="App.TFrame", height=54)
        header.pack(fill="x", padx=16, pady=(10, 6))
        header.pack_propagate(False)

        left_hdr = ttk.Frame(header, style="App.TFrame")
        left_hdr.pack(side="left", fill="y")

        dot = tk.Label(left_hdr, text="●", font=("Segoe UI", 14))
        dot.pack(side="left", pady=10, padx=(0, 6))
        self._themed_tk_widgets.append(("brand_dot", dot))

        ttk.Label(left_hdr, text="HA-ByteTrack", style="Brand.TLabel").pack(side="left", pady=10)
        ttk.Label(left_hdr, text="  Smart Object Tracker", style="SubBrand.TLabel").pack(side="left", pady=12)

        self.lbl_badge = tk.Label(
            left_hdr,
            textvariable=self.var_badge,
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=3,
        )
        self.lbl_badge.pack(side="left", padx=(12, 0), pady=12)
        self._themed_tk_widgets.append(("badge", self.lbl_badge))

        # Right Header: 3 Friendly KPI Pills + 1-Click Theme Switcher
        right_hdr = ttk.Frame(header, style="App.TFrame")
        right_hdr.pack(side="right", fill="y")

        self._add_kpi_pill(right_hdr, "IN VIEW", self.var_kpi_in_view, role="kpi_accent")
        self._add_kpi_pill(right_hdr, "TOTAL COUNTED", self.var_kpi_total)
        self._add_kpi_pill(right_hdr, "SPEED", self.var_kpi_speed, role="kpi_green")

        self.btn_theme = ttk.Button(
            right_hdr, text="🌙 Warm Dark", style="Soft.TButton", command=self._toggle_theme
        )
        self.btn_theme.pack(side="left", padx=(10, 0), pady=8)

        # 2) Main Content Area: Friendly Left Panel (295 px) + Hero Video Stage
        body = ttk.Frame(self.root, style="App.TFrame")
        body.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        left_col = ttk.Frame(body, style="App.TFrame", width=295)
        left_col.pack(side="left", fill="y", padx=(0, 14))
        left_col.pack_propagate(False)

        # Card 1: Demo Videos & Input Source
        c_src = self._make_card(left_col, padx=12, pady=10)
        ttk.Label(c_src, text="1. VIDEO SOURCE", style="SecTitle.TLabel").pack(anchor="w", pady=(0, 5))

        demo_values = list(self._demo_map.keys())
        self.cb_demo = ttk.Combobox(
            c_src,
            textvariable=self.var_demo_choice,
            values=demo_values,
            state="readonly",
            style="Soft.TCombobox",
        )
        self.cb_demo.pack(fill="x", pady=(0, 6))
        self.cb_demo.bind("<<ComboboxSelected>>", self._on_demo_selected)

        src_btns = ttk.Frame(c_src, style="Card.TFrame")
        src_btns.pack(fill="x", pady=(0, 4))
        ttk.Button(src_btns, text="📂 Your Video", style="Soft.TButton", command=self._browse_video).pack(
            side="left", fill="x", expand=True, padx=(0, 4)
        )
        ttk.Button(src_btns, text="📷 Webcam", style="Soft.TButton", command=self._select_webcam).pack(
            side="left", fill="x", expand=True, padx=(4, 0)
        )
        ttk.Label(c_src, textvariable=self.var_source_caption, style="CardMuted.TLabel").pack(anchor="w")

        # Card 2: What to Track & Speed/Quality
        c_cfg = self._make_card(left_col, padx=12, pady=10)
        ttk.Label(c_cfg, text="2. WHAT TO TRACK", style="SecTitle.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Combobox(
            c_cfg, textvariable=self.var_targets, values=TARGET_MODES, state="readonly", style="Soft.TCombobox"
        ).pack(fill="x", pady=(0, 9))

        ttk.Label(c_cfg, text="3. SPEED & QUALITY", style="SecTitle.TLabel").pack(anchor="w", pady=(0, 4))
        cb_qual = ttk.Combobox(
            c_cfg, textvariable=self.var_quality, values=QUALITY_MODES, state="readonly", style="Soft.TCombobox"
        )
        cb_qual.pack(fill="x")
        cb_qual.bind("<<ComboboxSelected>>", self._on_quality_selected)

        # Card 3: Simple Toggles
        c_opt = self._make_card(left_col, padx=12, pady=9)
        ttk.Label(c_opt, text="4. DISPLAY & COMPARE", style="SecTitle.TLabel").pack(anchor="w", pady=(0, 4))
        for text, var in [
            ("Compare Side-by-Side (ByteTrack vs Ours)", self.var_compare),
            ("Show Motion Trails", self.var_trails),
            ("Smooth Boxes & Natural Speed", self.var_smooth_pace),
            ("Save Tracked Video (.mp4)", self.var_save_mp4),
        ]:
            ttk.Checkbutton(c_opt, text=text, variable=var, style="Soft.TCheckbutton").pack(
                anchor="w", pady=2
            )

        # Collapsible Technical Settings (hidden by default for zero clutter!)
        self.btn_tech = ttk.Button(
            left_col,
            text="▸ Technical Settings & Custom Model",
            style="Link.TButton",
            command=self._toggle_tech,
        )
        self.btn_tech.pack(anchor="w", pady=(2, 2))

        self.tech_outer = tk.Frame(left_col, bd=0, highlightthickness=0)
        self._themed_tk_widgets.append(("border_box", self.tech_outer))
        tech_card = ttk.Frame(self.tech_outer, style="Card.TFrame", padding=(10, 8))
        tech_card.pack(fill="both", expand=True, padx=1, pady=1)

        row_ap = ttk.Frame(tech_card, style="Card.TFrame")
        row_ap.pack(fill="x", pady=(0, 5))
        ttk.Combobox(
            row_ap, textvariable=self.var_algo, values=ALGO_MODES, state="readonly", width=15, style="Soft.TCombobox"
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        cb_pre = ttk.Combobox(
            row_ap, textvariable=self.var_preset, values=PRESET_NAMES, state="readonly", width=13, style="Soft.TCombobox"
        )
        cb_pre.pack(side="left", fill="x", expand=True)
        cb_pre.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset(self.var_preset.get()))

        conf_hdr = ttk.Frame(tech_card, style="Card.TFrame")
        conf_hdr.pack(fill="x")
        ttk.Label(conf_hdr, text="Confidence Threshold", style="CardMuted.TLabel").pack(side="left")
        self.lbl_conf_val = ttk.Label(conf_hdr, text="0.50", style="CardMuted.TLabel")
        self.lbl_conf_val.pack(side="right")
        self.var_high_thresh.trace_add(
            "write", lambda *_a: self.lbl_conf_val.configure(text=f"{float(self.var_high_thresh.get()):.2f}")
        )
        ttk.Scale(
            tech_card, from_=0.20, to=0.85, variable=self.var_high_thresh, orient="horizontal", style="Card.Horizontal.TScale"
        ).pack(fill="x", pady=(1, 5))

        mod_row = ttk.Frame(tech_card, style="Card.TFrame")
        mod_row.pack(fill="x", pady=(0, 4))
        for idx, (lbl, var) in enumerate([
            ("NSA-KF", self.var_use_nsa),
            ("OADT", self.var_use_oadt),
            ("OCM+ORU", self.var_use_ocm_oru),
            ("CMC", self.var_use_cmc),
        ]):
            ttk.Checkbutton(mod_row, text=lbl, variable=var, style="Tech.TCheckbutton").pack(
                side="left", padx=(0, 6)
            )

        ttk.Checkbutton(
            tech_card, text="Single Person Lock (1 person + all other objects)",
            variable=self.var_single_person, style="Tech.TCheckbutton"
        ).pack(anchor="w", pady=(0, 4))

        cust_row = ttk.Frame(tech_card, style="Card.TFrame")
        cust_row.pack(fill="x")
        ttk.Button(cust_row, text="Load Custom .onnx...", style="Soft.TButton", command=self._browse_custom_model).pack(
            side="left"
        )
        ttk.Label(cust_row, textvariable=self.var_custom_model_lbl, style="CardMuted.TLabel").pack(
            side="left", padx=(6, 0)
        )

        # Right Area: Hero Video Stage + Friendly Playback Bar
        right_col = ttk.Frame(body, style="App.TFrame")
        right_col.pack(side="right", fill="both", expand=True)

        stage_outer = tk.Frame(right_col, bd=0, highlightthickness=0)
        stage_outer.pack(fill="both", expand=True)
        self._themed_tk_widgets.append(("border_box", stage_outer))

        stage_frame = ttk.Frame(stage_outer, style="Stage.TFrame")
        stage_frame.pack(fill="both", expand=True, padx=1, pady=1)

        self.canvas = tk.Canvas(stage_frame, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._canvas_placeholder_id = self.canvas.create_text(
            460,
            300,
            text="Select a demo video and click ▶ Start Tracking",
            fill="#9AA3B2",
            font=("Segoe UI", 13),
            justify="center",
        )

        # Bottom Playback & Timeline Bar
        bar = ttk.Frame(right_col, style="App.TFrame", padding=(0, 10, 0, 0))
        bar.pack(fill="x")

        ctrl_row = ttk.Frame(bar, style="App.TFrame")
        ctrl_row.pack(fill="x")

        self.btn_play_pause = ttk.Button(
            ctrl_row, text="▶ Start Tracking", style="Primary.TButton", command=self.toggle_play_pause
        )
        self.btn_play_pause.pack(side="left", padx=(0, 6))

        self.btn_stop = ttk.Button(
            ctrl_row, text="⏹ Stop", style="Soft.TButton", command=self.stop_tracking, state="disabled"
        )
        self.btn_stop.pack(side="left", padx=(0, 12))

        # Interactive timeline scrubber
        self.scrubber = ttk.Scale(
            ctrl_row,
            from_=0.0,
            to=100.0,
            variable=self.var_progress,
            orient="horizontal",
            style="Soft.Horizontal.TScale",
        )
        self.scrubber.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.scrubber.bind("<ButtonPress-1>", self._on_scrub_start)
        self.scrubber.bind("<ButtonRelease-1>", self._on_scrub_release)

        ttk.Label(ctrl_row, textvariable=self.var_frame_lbl, style="Status.TLabel", width=11).pack(
            side="left", padx=(0, 10)
        )

        ttk.Button(ctrl_row, text="📷 Screenshot", style="Soft.TButton", command=self._save_snapshot).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(ctrl_row, text="📁 Saved Files", style="Soft.TButton", command=self._open_results_folder).pack(
            side="left"
        )

        ttk.Label(bar, textvariable=self.var_status, style="Status.TLabel").pack(anchor="w", pady=(5, 0))

    def _add_kpi_pill(
        self,
        parent: ttk.Frame,
        caption: str,
        val_var: tk.StringVar,
        role: Optional[str] = None,
    ) -> None:
        outer = tk.Frame(parent, bd=0, highlightthickness=0)
        outer.pack(side="left", padx=(6, 0), pady=4)
        self._themed_tk_widgets.append(("border_box", outer))
        inner = ttk.Frame(outer, style="Card.TFrame", padding=(11, 4))
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        ttk.Label(inner, text=caption, style="KpiCap.TLabel").pack(anchor="w")
        if role is not None:
            lbl = tk.Label(inner, textvariable=val_var, font=("Segoe UI", 11, "bold"))
            lbl.pack(anchor="w")
            self._themed_tk_widgets.append((role, lbl))
        else:
            ttk.Label(inner, textvariable=val_var, style="KpiVal.TLabel").pack(anchor="w")

    def _toggle_tech(self) -> None:
        self._tech_open = not self._tech_open
        if self._tech_open:
            self.btn_tech.configure(text="▾ Technical Settings & Custom Model")
            self.tech_outer.pack(fill="x", pady=(2, 0))
        else:
            self.btn_tech.configure(text="▸ Technical Settings & Custom Model")
            self.tech_outer.pack_forget()

    # ------------------------------------------------------------------
    # Source Selection & Instant Preview
    # ------------------------------------------------------------------
    def _on_demo_selected(self, _event: Any = None) -> None:
        choice = self.var_demo_choice.get()
        entry = self._demo_map.get(choice)
        if entry is None:
            return
        path, rec_target = entry
        if self._is_running:
            self.stop_tracking()
        self.var_source.set(str(path))
        self.var_targets.set(rec_target)
        if self.var_preset.get() == "Webcam (Close-Up)":
            self.var_preset.set("Balanced (Auto)")
            self._apply_preset("Balanced (Auto)")
        self._refresh_source_caption()
        self._load_source_preview()
        self.var_status.set(f"Loaded demo: {choice} — press ▶ Start Tracking.")

    def _refresh_source_caption(self) -> None:
        src = self.var_source.get().strip()
        if src.isdigit():
            self.var_source_caption.set(f"Active: Live Webcam (Camera {src})")
        else:
            p = Path(src)
            name = p.name if p.name else src
            if len(name) > 32:
                name = name[:29] + "..."
            self.var_source_caption.set(f"File: {name}")

    def _load_source_preview(self) -> None:
        """Display frame 1 immediately on the video stage so users see what they picked."""
        src = self.var_source.get().strip()
        if not src or src.isdigit() or not Path(src).exists():
            return
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            return
        ok, frame = cap.read()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if ok and frame is not None:
            self._current_full_bgr = frame
            self.var_frame_lbl.set(f"0 / {total}" if total > 0 else "0 / 0")
            self.var_progress.set(0.0)
            self._render_bgr_to_canvas(frame)

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a Video File",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All Files", "*.*")],
        )
        if not path:
            return
        if self._is_running:
            self.stop_tracking()
        self.var_source.set(path)
        self.var_demo_choice.set(Path(path).name)
        if self.var_preset.get() == "Webcam (Close-Up)":
            self.var_preset.set("Balanced (Auto)")
            self._apply_preset("Balanced (Auto)")
        self._refresh_source_caption()
        self._load_source_preview()
        self.var_status.set(f"Selected video: {Path(path).name} — press ▶ Start Tracking.")

    def _select_webcam(self) -> None:
        if self._is_running:
            self.stop_tracking()
        self.var_source.set("0")
        self.var_demo_choice.set("Live Webcam (Camera 0)")
        if "Webcam (Close-Up)" in PRESET_CONFIGS:
            self.var_preset.set("Webcam (Close-Up)")
            self._apply_preset("Webcam (Close-Up)")
        self._refresh_source_caption()
        self.var_status.set("Webcam ready — press ▶ Start Tracking.")

    def _on_quality_selected(self, _event: Any = None) -> None:
        if self._custom_model_path is not None:
            self._custom_model_path = None
            self.var_custom_model_lbl.set("Using built-in YOLOX")
        if self._is_running:
            self.var_status.set("Speed/Quality changed — click Stop then Start Tracking to switch model.")

    def _browse_custom_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Load Custom Trained ONNX Model (YOLOX / YOLOv8 / YOLO11)",
            filetypes=[("ONNX Model", "*.onnx"), ("All Files", "*.*")],
        )
        if path:
            self._custom_model_path = Path(path)
            name = self._custom_model_path.name
            self.var_custom_model_lbl.set(name if len(name) <= 18 else name[:15] + "...")
            self.var_status.set(f"Custom ONNX model ready: {name}")

    def _save_snapshot(self) -> None:
        if self._current_full_bgr is None:
            messagebox.showinfo("Screenshot", "No video frame is displayed yet.")
            return
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = SNAPSHOT_DIR / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(out_path), self._current_full_bgr)
        self.var_status.set(f"Saved screenshot -> {out_path}")

    def _open_results_folder(self) -> None:
        res_dir = Path("results").resolve()
        res_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(res_dir))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showinfo("Saved Files", f"{res_dir}\n({exc})")

    # ------------------------------------------------------------------
    # Presets, Scrubbing & Live Parameters
    # ------------------------------------------------------------------
    def _on_scrub_start(self, _event: tk.Event) -> None:
        self._is_scrubbing = True

    def _on_scrub_release(self, _event: tk.Event) -> None:
        pct = float(self.var_progress.get())
        self._is_scrubbing = False
        if self._is_running:
            with self._param_lock:
                self._seek_target_pct = pct

    def _apply_preset(self, preset_name: str) -> None:
        factory = PRESET_CONFIGS.get(preset_name)
        if factory is None:
            return
        cfg = factory()
        self.var_use_nsa.set(cfg.use_nsa_kf)
        self.var_use_oadt.set(cfg.use_oadt)
        self.var_use_ocm_oru.set(cfg.use_ocm)
        self.var_use_cmc.set(cfg.use_cmc)
        self.var_high_thresh.set(cfg.track_high_thresh)
        self._sync_live_params()

    def _bind_traces(self) -> None:
        for v in (
            self.var_targets,
            self.var_trails,
            self.var_smooth_pace,
            self.var_single_person,
            self.var_preset,
            self.var_high_thresh,
            self.var_use_nsa,
            self.var_use_oadt,
            self.var_use_ocm_oru,
            self.var_use_cmc,
        ):
            v.trace_add("write", lambda *_a: self._sync_live_params())

    def _sync_live_params(self) -> None:
        preset_fn = PRESET_CONFIGS.get(self.var_preset.get(), HAByteTrackConfig.load_calibrated)
        base_cfg = preset_fn()
        snapshot = {
            "preset_cfg": base_cfg,
            "target_classes": TARGET_CLASSES_MAP.get(self.var_targets.get(), (0,)),
            "use_nsa_kf": bool(self.var_use_nsa.get()),
            "use_oadt": bool(self.var_use_oadt.get()),
            "use_ocm": bool(self.var_use_ocm_oru.get()),
            "use_ocr": bool(self.var_use_ocm_oru.get()),
            "use_oru": bool(self.var_use_ocm_oru.get()),
            "use_cmc": bool(self.var_use_cmc.get()),
            "close_up_limb_suppression": bool(base_cfg.use_closeup_limb_suppression),
            "max_persons": 1 if self.var_single_person.get() else 0,
            "track_high_thresh": float(self.var_high_thresh.get()),
            "track_buffer": int(base_cfg.track_buffer),
            "trail_len": 24 if self.var_trails.get() else 0,
            "smooth_boxes": bool(self.var_smooth_pace.get()),
            "realtime_pace": bool(self.var_smooth_pace.get()) and (self.smoke_test_frames == 0),
        }
        with self._param_lock:
            self._live_params = snapshot

    def _read_live_params(self) -> Tuple[Dict[str, Any], Optional[float]]:
        with self._param_lock:
            seek = self._seek_target_pct
            self._seek_target_pct = None
            return dict(self._live_params), seek

    # ------------------------------------------------------------------
    # Transport Controls
    # ------------------------------------------------------------------
    def toggle_play_pause(self) -> None:
        if not self._is_running:
            self.start_tracking()
            return
        t = THEMES[self._theme_name]
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_play_pause.configure(text="⏸ Pause")
            self.var_badge.set("● Tracking")
            self.lbl_badge.configure(fg=t["green"])
            self.var_status.set("Resumed tracking.")
        else:
            self._pause_event.set()
            self.btn_play_pause.configure(text="▶ Resume")
            self.var_badge.set("● Paused")
            self.lbl_badge.configure(fg=t["amber"])
            self.var_status.set("Paused.")

    def _resolve_model_path(self) -> Optional[Path]:
        if self._custom_model_path is not None and self._custom_model_path.exists():
            return self._custom_model_path
        chosen = QUALITY_PROFILES.get(self.var_quality.get())
        if chosen is not None and chosen.exists():
            return chosen
        for fallback in (
            Path("data/real_demo/yolox_tiny.onnx"),
            Path("data/real_demo/yolox_s.onnx"),
            Path("data/real_demo/yolox_nano.onnx"),
        ):
            if fallback.exists():
                return fallback
        return None

    def start_tracking(self) -> None:
        if self._is_running:
            return

        src = self.var_source.get().strip()
        if not src:
            messagebox.showerror("No Video Selected", "Choose a demo video, browse a file, or select Webcam.")
            return
        if not src.isdigit() and not Path(src).exists():
            messagebox.showerror("Video Not Found", f"File not found:\n{src}")
            return

        model_path = self._resolve_model_path()
        self._sync_live_params()

        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

        self._stop_event.clear()
        self._pause_event.clear()
        self._is_running = True
        self._smoke_rendered_frames = 0
        self.var_progress.set(0.0)

        t = THEMES[self._theme_name]
        self.btn_play_pause.configure(text="⏸ Pause")
        self.btn_stop.configure(state="normal")
        self.var_badge.set("● Tracking")
        self.lbl_badge.configure(fg=t["green"])

        mode_label = "Side-by-Side (ByteTrack vs HA-ByteTrack)" if self.var_compare.get() else self.var_algo.get()
        model_label = model_path.stem if model_path is not None else "OpenCV HOG"
        self.var_status.set(f"Tracking [{self.var_targets.get()}] • {mode_label} • {model_label}")

        worker_cfg = {
            "source": src,
            "compare_mode": bool(self.var_compare.get()),
            "algo": self.var_algo.get(),
            "model_path": str(model_path) if model_path is not None else "",
            "target_classes": TARGET_CLASSES_MAP.get(self.var_targets.get(), (0,)),
            "save_mp4": bool(self.var_save_mp4.get()),
            "mp4_path": str(DEFAULT_MP4_OUT),
            "max_frames": self.smoke_test_frames,
        }
        self._worker_thread = threading.Thread(target=self._tracking_worker, args=(worker_cfg,), daemon=True)
        self._worker_thread.start()

    def stop_tracking(self) -> None:
        if not self._is_running:
            return
        self._stop_event.set()
        self._pause_event.clear()
        self.var_status.set("Stopping...")

    def _finish_ui_state(self, status_msg: str, is_error: bool = False) -> None:
        t = THEMES[self._theme_name]
        self._is_running = False
        self.btn_play_pause.configure(text="▶ Start Tracking")
        self.btn_stop.configure(state="disabled")
        self.var_badge.set("● Error" if is_error else "● Ready")
        self.lbl_badge.configure(fg=t["coral"] if is_error else t["muted"])
        self.var_status.set(status_msg)

    # ------------------------------------------------------------------
    # Background Detection + Tracking + C++ Display Resize Worker
    # ------------------------------------------------------------------
    @staticmethod
    def _build_tracker(algo: str, params: Dict[str, Any]):
        cfg_base: HAByteTrackConfig = params["preset_cfg"]
        if algo == "HA-ByteTrack (Ours)":
            cfg = HAByteTrackConfig(
                track_high_thresh=params["track_high_thresh"],
                track_low_thresh=cfg_base.track_low_thresh,
                new_track_thresh=max(params["track_high_thresh"] + 0.10, 0.55),
                track_buffer=params["track_buffer"],
                match_thresh=cfg_base.match_thresh,
                second_match_thresh=cfg_base.second_match_thresh,
                nsa_beta_min=cfg_base.nsa_beta_min,
                nsa_alpha=cfg_base.nsa_alpha,
                nsa_gamma=cfg_base.nsa_gamma,
                oadt_scene_gain=cfg_base.oadt_scene_gain,
                oadt_occ_gain=cfg_base.oadt_occ_gain,
                ocm_weight=cfg_base.ocm_weight,
                ocr_thresh=cfg_base.ocr_thresh,
                diou_weight=cfg_base.diou_weight,
                scale_weight=cfg_base.scale_weight,
                use_nsa_kf=params["use_nsa_kf"],
                use_oadt=params["use_oadt"],
                use_ocm=params["use_ocm"],
                use_ocr=params["use_ocr"],
                use_oru=params["use_oru"],
                use_diou=cfg_base.use_diou,
                use_cmc=params["use_cmc"],
                use_nested_suppression=cfg_base.use_nested_suppression,
                use_closeup_limb_suppression=params["close_up_limb_suppression"],
                dup_contain_thresh=cfg_base.dup_contain_thresh,
                nested_prune_contain=cfg_base.nested_prune_contain,
                nested_prune_score_ratio=cfg_base.nested_prune_score_ratio,
                nested_prune_max_score=cfg_base.nested_prune_max_score,
                nested_prune_frames=cfg_base.nested_prune_frames,
            )
            return HAByteTrack(cfg)
        if algo == "ByteTrack":
            return ByteTrackTracker(
                track_high_thresh=params["track_high_thresh"],
                new_track_thresh=max(params["track_high_thresh"] + 0.10, 0.55),
                track_buffer=params["track_buffer"],
            )
        if algo == "OC-SORT":
            return OCSORTTracker(det_thresh=params["track_high_thresh"], max_age=params["track_buffer"])
        if algo == "BoT-SORT-Lite":
            return BoTSORTLiteTracker(
                track_high_thresh=params["track_high_thresh"],
                new_track_thresh=max(params["track_high_thresh"] + 0.10, 0.55),
                track_buffer=params["track_buffer"],
            )
        if algo == "SORT":
            return SORTTracker(det_thresh=params["track_high_thresh"], max_age=params["track_buffer"])
        raise ValueError(f"Unsupported tracker: {algo}")

    @staticmethod
    def _sync_tracker_live(tracker: Any, params: Dict[str, Any]) -> None:
        if isinstance(tracker, HAByteTrack) and type(tracker) is HAByteTrack:
            tracker.cfg.use_nsa_kf = params["use_nsa_kf"]
            tracker.cfg.use_oadt = params["use_oadt"]
            tracker.cfg.use_ocm = params["use_ocm"]
            tracker.cfg.use_ocr = params["use_ocr"]
            tracker.cfg.use_oru = params["use_oru"]
            tracker.cfg.use_cmc = params["use_cmc"]
            tracker.cfg.use_closeup_limb_suppression = params["close_up_limb_suppression"]
            tracker.cfg.track_high_thresh = params["track_high_thresh"]

    @staticmethod
    def _collect_draw(
        tracks: list,
        trails: Dict[int, List[Tuple[int, int]]],
        unique_ids: set[int],
        trail_len: int,
        smooth: bool,
    ) -> List[Tuple[int, np.ndarray, float, str]]:
        out: List[Tuple[int, np.ndarray, float, str]] = []
        for t in tracks:
            b = t.display_tlbr(smooth=smooth)
            tid = int(t.track_id)
            unique_ids.add(tid)
            cid = getattr(t, "class_id", 0)
            cls_name = COCO_CLASSES[cid] if 0 <= cid < len(COCO_CLASSES) else ""
            out.append((tid, b, float(t.score), cls_name))
            if trail_len > 0:
                cx = int(round(0.5 * (b[0] + b[2])))
                cy = int(round(b[3]))
                trails[tid].append((cx, cy))
                if len(trails[tid]) > trail_len:
                    trails[tid] = trails[tid][-trail_len:]
        return out

    def _tracking_worker(self, wcfg: Dict[str, Any]) -> None:
        cap: Optional[cv2.VideoCapture] = None
        writer: Optional[cv2.VideoWriter] = None

        try:
            src: int | str = int(wcfg["source"]) if wcfg["source"].isdigit() else wcfg["source"]
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video source: {wcfg['source']}")

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if fps_in <= 1.0 or fps_in > 120.0:
                fps_in = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if isinstance(src, int) or total_frames <= 0:
                total_frames = 0

            params, _ = self._read_live_params()
            cfg_base: HAByteTrackConfig = params["preset_cfg"]
            if wcfg["model_path"]:
                detector = ONNXYOLOXDetector(
                    model_path=wcfg["model_path"],
                    score_thresh=0.10,
                    nms_thresh=0.45,
                    target_classes=wcfg["target_classes"],
                    contain_thresh=float(cfg_base.dup_contain_thresh),
                    contain_score_ratio=float(cfg_base.nested_prune_score_ratio),
                    contain_max_score=float(cfg_base.nested_prune_max_score),
                    close_up_limb_suppression=params["close_up_limb_suppression"],
                    max_persons=params["max_persons"],
                )
            else:
                detector = OpenCVHOGPersonDetector(score_thresh=0.10, nms_thresh=0.45)

            compare_mode = bool(wcfg["compare_mode"])
            algo = wcfg["algo"]

            if compare_mode:
                bt_trk = self._build_tracker("ByteTrack", params)
                ha_trk = self._build_tracker("HA-ByteTrack (Ours)", params)
                single_trk = None
                out_size = (width * 2 + 4, height)
            else:
                bt_trk = None
                ha_trk = None
                single_trk = self._build_tracker(algo, params)
                out_size = (width, height)

            if wcfg["save_mp4"]:
                mp4_path = Path(wcfg["mp4_path"])
                mp4_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, out_size)

            trails_main: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            trails_bt: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            unique_main: set[int] = set()
            unique_bt: set[int] = set()

            frame_idx = 0
            max_frames = int(wcfg["max_frames"])
            target_dt = 1.0 / min(fps_in, 30.0)

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.03)
                    continue

                loop_start = time.perf_counter()
                params, seek_pct = self._read_live_params()

                # Handle interactive timeline seek on video files
                if seek_pct is not None and total_frames > 0 and not isinstance(src, int):
                    target_f = max(0, min(total_frames - 1, int(round((seek_pct / 100.0) * total_frames))))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                    frame_idx = target_f
                    trails_main.clear()
                    trails_bt.clear()
                    if compare_mode and bt_trk is not None and ha_trk is not None:
                        bt_trk.reset()
                        ha_trk.reset()
                    elif single_trk is not None:
                        single_trk.reset()

                ok, frame = cap.read()
                if not ok:
                    break
                if isinstance(src, int):
                    frame = cv2.flip(frame, 1)
                frame_idx += 1

                trail_len = params["trail_len"]
                smooth = params["smooth_boxes"]
                if isinstance(detector, ONNXYOLOXDetector):
                    detector.target_classes = params["target_classes"]
                    detector.close_up_limb_suppression = params["close_up_limb_suppression"]
                    detector.max_persons = params["max_persons"]

                t0 = time.perf_counter()
                dets = detector.detect(frame, return_classes=True)
                det_dt = time.perf_counter() - t0

                t1 = time.perf_counter()
                if compare_mode and bt_trk is not None and ha_trk is not None:
                    self._sync_tracker_live(ha_trk, params)
                    bt_tracks = bt_trk.update(dets, frame=frame)
                    ha_tracks = ha_trk.update(dets, frame=frame)
                    trk_dt = time.perf_counter() - t1

                    bt_draw = self._collect_draw(bt_tracks, trails_bt, unique_bt, trail_len, smooth)
                    ha_draw = self._collect_draw(ha_tracks, trails_main, unique_main, trail_len, smooth)

                    vis_bt = draw_tracks_on_frame(
                        frame,
                        bt_draw,
                        trails=trails_bt if trail_len > 0 else None,
                        banner_text=f"ByteTrack  |  In View: {len(bt_draw)}  |  Total IDs: {len(unique_bt)}",
                    )
                    vis_ha = draw_tracks_on_frame(
                        frame,
                        ha_draw,
                        trails=trails_main if trail_len > 0 else None,
                        banner_text=f"HA-ByteTrack (Ours)  |  In View: {len(ha_draw)}  |  Total IDs: {len(unique_main)}",
                    )
                    divider = np.full((height, 4, 3), 235, dtype=np.uint8)
                    vis_bgr = np.hstack([vis_bt, divider, vis_ha])
                    in_view_str = f"{len(bt_draw)} vs {len(ha_draw)}"
                    total_str = f"BT:{len(unique_bt)} | HA:{len(unique_main)}"
                else:
                    assert single_trk is not None
                    self._sync_tracker_live(single_trk, params)
                    tracks = single_trk.update(dets, frame=frame)
                    trk_dt = time.perf_counter() - t1

                    draw_list = self._collect_draw(tracks, trails_main, unique_main, trail_len, smooth)
                    vis_bgr = draw_tracks_on_frame(
                        frame,
                        draw_list,
                        trails=trails_main if trail_len > 0 else None,
                        banner_text=f"{algo}  |  In View: {len(draw_list)}  |  Total IDs: {len(unique_main)}",
                    )
                    in_view_str = str(len(draw_list))
                    total_str = str(len(unique_main))

                if writer is not None:
                    writer.write(vis_bgr)

                # Resize for display in C++ inside worker thread
                cw = max(self._canvas_w, 64)
                ch = max(self._canvas_h, 64)
                vh, vw = vis_bgr.shape[:2]
                scale = min(cw / float(vw), ch / float(vh))
                nw = max(1, int(round(vw * scale)))
                nh = max(1, int(round(vh * scale)))
                disp_bgr = (
                    cv2.resize(vis_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    if (nw, nh) != (vw, vh)
                    else vis_bgr
                )
                disp_rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)

                e2e_fps = 1.0 / max(det_dt + trk_dt, 1e-6)
                pct = (100.0 * frame_idx / total_frames) if total_frames > 0 else 0.0

                self._push_latest(
                    {
                        "kind": "frame",
                        "disp_rgb": disp_rgb,
                        "full_bgr": vis_bgr,
                        "frame_text": f"{frame_idx} / {total_frames}" if total_frames > 0 else f"Live #{frame_idx}",
                        "in_view": in_view_str,
                        "total": total_str,
                        "speed": f"{e2e_fps:.1f} FPS",
                        "progress": pct,
                    }
                )

                if max_frames > 0 and frame_idx >= max_frames:
                    break

                if params["realtime_pace"] and not isinstance(src, int):
                    rem = target_dt - (time.perf_counter() - loop_start)
                    if rem > 0.002:
                        time.sleep(rem)

            saved_note = f" • Saved to {wcfg['mp4_path']}" if wcfg["save_mp4"] else ""
            done_msg = (
                f"Stopped at frame {frame_idx}{saved_note}"
                if self._stop_event.is_set()
                else f"Finished {frame_idx} frames{saved_note}"
            )
            self._push_blocking({"kind": "done", "status": done_msg})

        except Exception as exc:
            self._push_blocking({"kind": "error", "message": str(exc)})
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()

    def _push_latest(self, item: Dict[str, Any]) -> None:
        if self._frame_queue.full():
            try:
                old = self._frame_queue.get_nowait()
                if old.get("kind") != "frame":
                    self._frame_queue.put_nowait(old)
                    return
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            pass

    def _push_blocking(self, item: Dict[str, Any]) -> None:
        while not self._frame_queue.empty():
            try:
                old = self._frame_queue.get_nowait()
                if old.get("kind") == "frame":
                    continue
            except queue.Empty:
                break
        try:
            self._frame_queue.put(item, timeout=0.5)
        except queue.Full:
            pass

    # ------------------------------------------------------------------
    # Main-Thread Queue Polling & Canvas Rendering
    # ------------------------------------------------------------------
    def _poll_queue(self) -> None:
        latest: Optional[Dict[str, Any]] = None
        terminal: Optional[Dict[str, Any]] = None

        while True:
            try:
                item = self._frame_queue.get_nowait()
            except queue.Empty:
                break
            if item.get("kind") == "frame":
                latest = item
            else:
                terminal = item

        if latest is not None:
            self._current_full_bgr = latest["full_bgr"]
            self.var_frame_lbl.set(latest["frame_text"])
            self.var_kpi_in_view.set(latest["in_view"])
            self.var_kpi_total.set(latest["total"])
            self.var_kpi_speed.set(latest["speed"])
            if not self._is_scrubbing:
                self.var_progress.set(latest["progress"])
            self._blit_rgb(latest["disp_rgb"])
            self._smoke_rendered_frames += 1

        if terminal is not None:
            if terminal.get("kind") == "error":
                msg = terminal.get("message", "Unknown error")
                self._finish_ui_state(f"Error: {msg}", is_error=True)
                if self.smoke_test_frames > 0:
                    self.smoke_test_exit_code = 1
                    self._on_close()
                    return
                messagebox.showerror("Tracking Error", msg)
            else:
                self._finish_ui_state(terminal.get("status", "Completed."), is_error=False)
                if self.smoke_test_frames > 0:
                    if self._smoke_rendered_frames <= 0:
                        self.smoke_test_exit_code = 1
                    self._on_close()
                    return

        self._poll_after_id = self.root.after(15, self._poll_queue)

    def _render_bgr_to_canvas(self, bgr: np.ndarray) -> None:
        cw = max(self._canvas_w, 64)
        ch = max(self._canvas_h, 64)
        vh, vw = bgr.shape[:2]
        scale = min(cw / float(vw), ch / float(vh))
        nw = max(1, int(round(vw * scale)))
        nh = max(1, int(round(vh * scale)))
        disp = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self._blit_rgb(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))

    def _on_canvas_resize(self, event: tk.Event) -> None:
        self._canvas_w = max(int(event.width), 64)
        self._canvas_h = max(int(event.height), 64)
        if self._current_full_bgr is not None and not self._is_running:
            self._render_bgr_to_canvas(self._current_full_bgr)
        elif self._canvas_placeholder_id is not None:
            self.canvas.coords(self._canvas_placeholder_id, self._canvas_w // 2, self._canvas_h // 2)

    def _blit_rgb(self, disp_rgb: np.ndarray) -> None:
        photo = ImageTk.PhotoImage(Image.fromarray(disp_rgb))
        self._current_photo = photo

        if self._canvas_placeholder_id is not None:
            self.canvas.delete(self._canvas_placeholder_id)
            self._canvas_placeholder_id = None

        cx, cy = self._canvas_w // 2, self._canvas_h // 2
        if self._canvas_image_id is None:
            self._canvas_image_id = self.canvas.create_image(cx, cy, image=photo, anchor="center")
        else:
            self.canvas.coords(self._canvas_image_id, cx, cy)
            self.canvas.itemconfigure(self._canvas_image_id, image=photo)

    def _on_close(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)

        try:
            self.root.destroy()
        except tk.TclError:
            pass


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ha-bytetrack-gui",
        description="Launch the eye-friendly Native Windows Studio for HA-ByteTrack.",
    )
    parser.add_argument(
        "--input",
        "-i",
        default=None,
        help="Optional initial video path or camera index (e.g. 0).",
    )
    parser.add_argument(
        "--smoke-test",
        type=int,
        default=0,
        help="Run N frames automatically and exit (for automated testing).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        pass

    root = tk.Tk()
    app = HAByteTrackGUI(
        root,
        initial_input=args.input,
        smoke_test_frames=args.smoke_test,
    )
    root.mainloop()
    return int(app.smoke_test_exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
