"""Run HA-ByteTrack or baseline trackers on any video file or webcam."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ha_bytetrack.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
