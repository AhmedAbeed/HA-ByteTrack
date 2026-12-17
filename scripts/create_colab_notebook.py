"""Generate a clean, ready-to-run Google Colab GPU notebook for MOT17/MOT20/DanceTrack."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "mot17_dancetrack_colab.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["colab"] = {
        "name": "HA_ByteTrack_MOT17_DanceTrack_Colab.ipynb",
        "provenance": [],
        "gpuType": "T4",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# HA-ByteTrack: Official MOT17 / MOT20 / DanceTrack GPU Evaluation Notebook

This companion Google Colab notebook reproduces the **HA-ByteTrack** (*Hybrid Adaptive ByteTrack*) pipeline and compares it against **SORT**, **ByteTrack**, **OC-SORT**, and **BoT-SORT-Lite** on:
1. Standard **MOTChallenge** benchmarks (**MOT17**, **MOT20**, **DanceTrack**), using either pre-extracted detections (`det/det.txt`) or GPU-accelerated **YOLOX / YOLOv8** detections.
2. Any custom video file (MP4/AVI) uploaded to Colab or mounted from Google Drive.

**Hardware recommendation:** Enable a free Colab GPU (`Runtime -> Change runtime type -> T4 GPU`) for fast neural detection; the HA-ByteTrack association module itself runs at real-time speed even on CPU."""
        ),
        nbf.v4.new_code_cell(
            """# 1. Check GPU & Mount Google Drive (optional)
!nvidia-smi
import os, sys
from pathlib import Path

# Option A: Mount Google Drive if you uploaded the Master/ project folder or MOT17 datasets
# from google.colab import drive
# drive.mount('/content/drive')
# PROJECT_DIR = Path('/content/drive/MyDrive/Master')

# Option B: Local Colab workspace (upload or git clone your repo here)
PROJECT_DIR = Path('/content/Master')
print("Expected project directory:", PROJECT_DIR)"""
        ),
        nbf.v4.new_code_cell(
            """# 2. Install Dependencies & Editable ha-bytetrack Package
!pip install -q numpy scipy opencv-python-headless matplotlib pandas onnxruntime ultralytics tabulate
if (PROJECT_DIR / "pyproject.toml").exists():
    !pip install -q -e {PROJECT_DIR} --no-build-isolation --no-deps
    sys.path.insert(0, str(PROJECT_DIR / "src"))
    sys.path.insert(0, str(PROJECT_DIR))
    print("ha_bytetrack loaded successfully!")
else:
    print("Upload or clone the Master/ repository into /content/Master before running.")"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Dataset Directory Layout (MOT17 / MOT20 / DanceTrack)

Place MOTChallenge-formatted sequences in the following layout (standard `FoundationVision/ByteTrack` convention):
```text
datasets/
  MOT17/
    train/
      MOT17-02-FRCNN/
        gt/gt.txt
        det/det.txt
        img1/000001.jpg ...
        seqinfo.ini
      ...
  DanceTrack/
    val/
      dancetrack0004/
        gt/gt.txt
        img1/00000001.jpg ...
        seqinfo.ini
```
For **MOT17 half-validation** (matching ByteTrack's ECCV 2022 ablation protocol), set `HALF_VAL = True` below to evaluate on the second half of each training sequence."""
        ),
        nbf.v4.new_code_cell(
            """# 4. Run HA-ByteTrack & Baselines on MOT17 / MOT20 / DanceTrack Split
import configparser
import time
import cv2
import numpy as np
import pandas as pd

from ha_bytetrack import (
    SORTTracker,
    ByteTrackTracker,
    OCSORTTracker,
    BoTSORTLiteTracker,
    HAByteTrack,
    HAByteTrackConfig,
)
from ha_bytetrack.mot_io import load_mot_file, save_mot_results
from eval.metrics import evaluate_mot_sequence, aggregate_mot_metrics

DATASET_ROOT = Path("/content/datasets/MOT17/train")  # Update to MOT20/train or DanceTrack/val
HALF_VAL = True            # Evaluate second half of each sequence (ByteTrack validation split)
USE_YOLO_DETECTOR = False  # Set True to run YOLOv8x/YOLOX GPU detector on img1/ instead of det/det.txt
USE_FRAME_CMC = True       # Load video frames for Sparse Optical Flow CMC

def evaluate_mot_folder(dataset_root: Path, half_val: bool = True, use_yolo: bool = False):
    if not dataset_root.exists():
        print(f"Dataset root not found: {dataset_root}")
        print("Running built-in 6-regime MOT stress-test suite instead for verification...")
        !python {PROJECT_DIR / "scripts" / "run_benchmarks.py"}
        return

    yolo_model = None
    if use_yolo:
        from ultralytics import YOLO
        yolo_model = YOLO("yolov8l.pt")

    seq_dirs = sorted([d for d in dataset_root.iterdir() if d.is_dir() and (d / "gt" / "gt.txt").exists()])
    print(f"Found {len(seq_dirs)} MOTChallenge sequences under {dataset_root}")

    tracker_factories = {
        "SORT": lambda: SORTTracker(),
        "ByteTrack": lambda: ByteTrackTracker(),
        "OC-SORT": lambda: OCSORTTracker(),
        "BoT-SORT-Lite": lambda: BoTSORTLiteTracker(),
        "HA-ByteTrack": lambda: HAByteTrack(HAByteTrackConfig()),
    }
    results_by_tracker = {k: [] for k in tracker_factories}

    for seq_dir in seq_dirs:
        cfg = configparser.ConfigParser()
        cfg.read(seq_dir / "seqinfo.ini")
        seq_len = int(cfg["Sequence"]["seqLength"])
        im_dir = seq_dir / cfg["Sequence"].get("imDir", "img1")
        im_ext = cfg["Sequence"].get("imExt", ".jpg")
        start_f = (seq_len // 2 + 1) if half_val else 1

        gt_all = load_mot_file(seq_dir / "gt" / "gt.txt")
        gt_eval = {f: gt_all[f] for f in range(start_f, seq_len + 1) if f in gt_all}

        # Prepare detections per frame
        dets_by_frame = {}
        if not use_yolo and (seq_dir / "det" / "det.txt").exists():
            det_raw = load_mot_file(seq_dir / "det" / "det.txt")
            for f in range(start_f, seq_len + 1):
                arr = det_raw.get(f, np.empty((0, 6)))
                dets_by_frame[f] = arr[:, 1:6] if len(arr) > 0 else np.empty((0, 5))
        else:
            for f in range(start_f, seq_len + 1):
                img_path = im_dir / f"{f:06d}{im_ext}"
                if not img_path.exists():
                    img_path = im_dir / f"{f:08d}{im_ext}"
                img = cv2.imread(str(img_path))
                res = yolo_model.predict(img, classes=[0], conf=0.10, verbose=False)[0]
                if len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    conf = res.boxes.conf.cpu().numpy()[:, None]
                    dets_by_frame[f] = np.hstack([xyxy, conf])
                else:
                    dets_by_frame[f] = np.empty((0, 5))

        for name, factory in tracker_factories.items():
            trk = factory()
            preds = {}
            t0 = time.perf_counter()
            for f in range(start_f, seq_len + 1):
                frame = None
                if USE_FRAME_CMC and im_dir.exists():
                    img_path = im_dir / f"{f:06d}{im_ext}"
                    if not img_path.exists():
                        img_path = im_dir / f"{f:08d}{im_ext}"
                    if img_path.exists():
                        frame = cv2.imread(str(img_path))
                active = trk.update(dets_by_frame[f], frame=frame)
                preds[f] = (
                    np.array([[t.track_id, *t.tlbr, t.score] for t in active], dtype=np.float64)
                    if active
                    else np.empty((0, 6))
                )
            fps = (seq_len - start_f + 1) / max(time.perf_counter() - t0, 1e-6)
            metrics = evaluate_mot_sequence(gt_eval, preds, fps=fps)
            results_by_tracker[name].append(metrics)

    rows = []
    for name, mlist in results_by_tracker.items():
        agg = aggregate_mot_metrics(mlist)
        rows.append({
            "Tracker": name,
            "HOTA": round(agg.HOTA, 2),
            "DetA": round(agg.DetA, 2),
            "AssA": round(agg.AssA, 2),
            "MOTA": round(agg.MOTA, 2),
            "IDF1": round(agg.IDF1, 2),
            "IDSW": agg.IDSW,
            "Frag": agg.Frag,
            "FPS": round(agg.FPS, 1),
        })
    df = pd.DataFrame(rows)
    display(df)
    return df

evaluate_mot_folder(DATASET_ROOT, half_val=HALF_VAL, use_yolo=USE_YOLO_DETECTOR)"""
        ),
        nbf.v4.new_markdown_cell(
            """## 5. Run HA-ByteTrack on Any Custom Video (GPU YOLOv8 / YOLOX)
Upload an `.mp4` or `.avi` file to `/content/input_video.mp4` and run the cell below to render a tracked output video with bounding boxes, IDs, and trajectories."""
        ),
        nbf.v4.new_code_cell(
            """# 5. Custom Video Inference Demo
def track_custom_video(video_in: str, video_out: str = "/content/ha_bytetrack_out.mp4", model_weights: str = "yolov8n.pt"):
    from ultralytics import YOLO
    from collections import defaultdict
    from ha_bytetrack.mot_io import draw_tracks_on_frame

    model = YOLO(model_weights)
    tracker = HAByteTrack(HAByteTrackConfig())
    cap = cv2.VideoCapture(video_in)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    trails = defaultdict(list)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        res = model.predict(frame, classes=[0], conf=0.10, verbose=False)[0]
        dets = (
            np.hstack([res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()[:, None]])
            if len(res.boxes) > 0
            else np.empty((0, 5))
        )
        tracks = tracker.update(dets, frame=frame)
        draw_list = []
        for t in tracks:
            b = t.tlbr
            trails[t.track_id].append((int(0.5 * (b[0] + b[2])), int(b[3])))
            trails[t.track_id] = trails[t.track_id][-30:]
            draw_list.append((t.track_id, b, t.score))
        vis = draw_tracks_on_frame(
            frame,
            draw_list,
            trails=trails,
            banner_text=f"HA-ByteTrack | Frame {frame_idx} | Active: {len(draw_list)}",
        )
        writer.write(vis)

    cap.release()
    writer.release()
    print(f"Saved tracked video ({frame_idx} frames) to {video_out}")

# Example usage:
# track_custom_video("/content/input_video.mp4")"""
        ),
    ]

    nb["cells"] = cells
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote valid Colab notebook to {NB_PATH}")


if __name__ == "__main__":
    build_notebook()
