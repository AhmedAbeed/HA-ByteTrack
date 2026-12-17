"""MOTChallenge Format I/O and Visual Tracking Overlay Utilities."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def load_mot_file(path: str | Path) -> Dict[int, np.ndarray]:
    """Load MOTChallenge gt.txt or det.txt into {frame_id: array([id, x1, y1, x2, y2, score])}.

    MOTChallenge line format:
        frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z
    """
    frames: Dict[int, List[List[float]]] = defaultdict(list)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MOT file not found: {p}")

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            frame_id = int(float(parts[0]))
            obj_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            conf = float(parts[6])
            if w <= 0 or h <= 0:
                continue
            # MOT17 gt.txt sometimes marks ignored regions with conf==0
            if conf <= 0.0 and obj_id > 0:
                continue
            frames[frame_id].append([obj_id, x, y, x + w, y + h, conf])

    return {
        fid: np.asarray(rows, dtype=np.float64)
        for fid, rows in sorted(frames.items())
    }


def save_mot_results(
    path: str | Path, tracks_by_frame: Dict[int, List[Tuple[int, np.ndarray, float]]]
) -> None:
    """Save tracking results in standard MOTChallenge format.

    tracks_by_frame maps frame_id -> list of (track_id, tlbr_box, score).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for frame_id in sorted(tracks_by_frame.keys()):
            for tid, tlbr, score in tracks_by_frame[frame_id]:
                x1, y1, x2, y2 = float(tlbr[0]), float(tlbr[1]), float(tlbr[2]), float(tlbr[3])
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                f.write(
                    f"{frame_id},{int(tid)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{score:.4f},-1,-1,-1\n"
                )


def id_to_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic visually distinct BGR color for a track ID."""
    tid = int(track_id) * 37
    r = (tid * 17 + 73) % 200 + 55
    g = (tid * 31 + 149) % 200 + 55
    b = (tid * 47 + 211) % 200 + 55
    return (int(b), int(g), int(r))


def draw_tracks_on_frame(
    frame: np.ndarray,
    tracks: List[Tuple[Any, ...]],
    trails: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    banner_text: Optional[str] = None,
    inplace: bool = False,
    corner_style: bool = True,
) -> np.ndarray:
    """Draw tracked bounding boxes, ID badges, motion trails, and optional HUD banner.

    Each element in `tracks` may be (tid, tlbr, score) or (tid, tlbr, score, class_name).
    """
    if cv2 is None:
        return frame
    vis = frame if inplace else frame.copy()
    h, w = vis.shape[:2]

    if trails is not None:
        for tid, pts in trails.items():
            n_pts = len(pts)
            if n_pts < 2:
                continue
            color = id_to_color(tid)
            for i in range(1, n_pts):
                thickness = 1 if i < n_pts // 2 else 2
                cv2.line(vis, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    for trk_item in tracks:
        tid = int(trk_item[0])
        tlbr = trk_item[1]
        score = float(trk_item[2])
        cls_name = str(trk_item[3]) if len(trk_item) >= 4 and trk_item[3] else ""

        x1, y1, x2, y2 = [int(round(v)) for v in tlbr]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = id_to_color(tid)

        if corner_style:
            bw, bh = x2 - x1, y2 - y1
            clen = max(4, min(12, bw // 3, bh // 3))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)
            cv2.line(vis, (x1, y1), (x1 + clen, y1), color, 2)
            cv2.line(vis, (x1, y1), (x1, y1 + clen), color, 2)
            cv2.line(vis, (x2, y1), (x2 - clen, y1), color, 2)
            cv2.line(vis, (x2, y1), (x2, y1 + clen), color, 2)
            cv2.line(vis, (x1, y2), (x1 + clen, y2), color, 2)
            cv2.line(vis, (x1, y2), (x1, y2 - clen), color, 2)
            cv2.line(vis, (x2, y2), (x2 - clen, y2), color, 2)
            cv2.line(vis, (x2, y2), (x2, y2 - clen), color, 2)
            label = f"#{tid} {cls_name} {score:.2f}" if cls_name else f"#{tid} {score:.2f}"
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"ID:{tid} {cls_name} {score:.2f}" if cls_name else f"ID:{tid} {score:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        ly = max(y1 - 4, th + 5)
        cv2.rectangle(vis, (x1, ly - th - 5), (x1 + tw + 7, ly + 1), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (12, 14, 20),
            1,
            cv2.LINE_AA,
        )

    if banner_text:
        bh = min(32, h)
        roi = vis[:bh, :]
        vis[:bh, :] = (
            roi.astype(np.uint16) * 56 // 256
            + np.array([16, 19, 27], dtype=np.uint16)
        ).astype(np.uint8)
        cv2.putText(
            vis,
            banner_text,
            (12, min(22, bh - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )

    return vis
