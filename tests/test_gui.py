"""End-to-end smoke and UI interaction tests for the Native Windows Desktop GUI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tkinter as tk

from ha_bytetrack.gui import DEMO_CATALOG, HAByteTrackGUI


def test_gui_smoke_run_on_palace_demo_video() -> None:
    sample = Path("data/demo_videos/palace_crowd.mp4")
    assert sample.exists(), f"Expected real open-source demo video at {sample}"
    proc = subprocess.run(
        [sys.executable, "-m", "ha_bytetrack.gui", "--input", str(sample), "--smoke-test", "6"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"GUI smoke test failed: {proc.stderr}"


def test_gui_theme_toggle_and_demo_switcher() -> None:
    root = tk.Tk()
    root.withdraw()
    try:
        app = HAByteTrackGUI(root, smoke_test_frames=0)
        assert app._theme_name == "light"
        app._toggle_theme()
        assert app._theme_name == "dark"
        app._toggle_theme()
        assert app._theme_name == "light"

        # Every curated demo in DEMO_CATALOG should be discovered and selectable
        assert len(app._demo_map) == len(DEMO_CATALOG)
        first_label = next(iter(app._demo_map.keys()))
        second_label = list(app._demo_map.keys())[1]
        app.var_demo_choice.set(second_label)
        app._on_demo_selected()
        assert app.var_source.get() == str(app._demo_map[second_label][0])
        assert app.var_targets.get() == app._demo_map[second_label][1]
        assert app._current_full_bgr is not None
        assert first_label != second_label
    finally:
        app._on_close()
