"""Command-line interface for running HA-ByteTrack (and baselines) on videos.

Example usage:
    ha-bytetrack --input data/real_demo/vtest.avi --output results/tracked.mp4
    python scripts/track_video.py --input video.mp4 --tracker ha_bytetrack --save-mot results/tracks.txt
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .baselines import (
    BoTSORTLiteTracker,
    ByteTrackTracker,
    OCSORTTracker,
    SORTTracker,
)
from .detector import ONNXYOLOXDetector, OpenCVHOGPersonDetector
from .ha_bytetrack import HAByteTrack, HAByteTrackConfig
from .mot_io import draw_tracks_on_frame, save_mot_results


def build_tracker(args: argparse.Namespace):
    name = args.tracker.lower()
    if name == "ha_bytetrack":
        cfg = HAByteTrackConfig.load_calibrated(
            track_high_thresh=args.high_thresh,
            track_low_thresh=args.low_thresh,
            new_track_thresh=args.new_thresh,
            track_buffer=args.track_buffer,
            use_nsa_kf=not args.no_nsa,
            use_oadt=not args.no_oadt,
            use_ocm=not args.no_ocm,
            use_oru=not args.no_oru,
            use_ocr=not args.no_ocr,
            use_diou=not args.no_diou,
            use_cmc=not args.no_cmc,
        )
        return HAByteTrack(cfg)
    if name == "bytetrack":
        return ByteTrackTracker(
            track_high_thresh=args.high_thresh,
            track_low_thresh=args.low_thresh,
            new_track_thresh=args.new_thresh,
            track_buffer=args.track_buffer,
        )
    if name == "ocsort":
        return OCSORTTracker(det_thresh=args.high_thresh, max_age=args.track_buffer)
    if name == "botsort_lite":
        return BoTSORTLiteTracker(
            track_high_thresh=args.high_thresh,
            track_low_thresh=args.low_thresh,
            new_track_thresh=args.new_thresh,
            track_buffer=args.track_buffer,
        )
    if name == "sort":
        return SORTTracker(det_thresh=args.high_thresh, max_age=args.track_buffer)
    raise ValueError(f"Unknown tracker: {args.tracker}")


def parse_classes(spec: str) -> Optional[Tuple[int, ...]]:
    s = spec.strip().lower()
    if s in ("all", "*", "none", ""):
        return None
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ha-bytetrack",
        description="Run HA-ByteTrack or baseline MOT trackers on a video file or webcam.",
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Path to input video file (.mp4/.avi) or integer camera index (e.g., 0).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output annotated video path (.mp4).",
    )
    parser.add_argument(
        "--save-mot",
        default=None,
        help="Optional output path to export trajectories in MOTChallenge .txt format.",
    )
    parser.add_argument(
        "--tracker",
        default="ha_bytetrack",
        choices=["ha_bytetrack", "bytetrack", "ocsort", "botsort_lite", "sort"],
        help="Tracker algorithm to execute (default: ha_bytetrack).",
    )
    parser.add_argument(
        "--detector",
        default="yolox",
        choices=["yolox", "hog"],
        help="Object detector backend (default: yolox ONNX).",
    )
    parser.add_argument(
        "--model",
        default="data/real_demo/yolox_tiny.onnx",
        help="Path to YOLOX / YOLOv8 / YOLO11 ONNX weights (default: data/real_demo/yolox_tiny.onnx).",
    )
    parser.add_argument(
        "--classes",
        default="0",
        help="Comma-separated COCO class IDs to track (0=person, or 'all').",
    )
    parser.add_argument("--high-thresh", type=float, default=0.50)
    parser.add_argument("--low-thresh", type=float, default=0.10)
    parser.add_argument("--new-thresh", type=float, default=0.60)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--nms-thresh", type=float, default=0.45)
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=all).")
    parser.add_argument("--trail-len", type=int, default=25, help="Trajectory tail length in frames.")
    parser.add_argument("--no-nsa", action="store_true", help="Disable NSA-KF.")
    parser.add_argument("--no-oadt", action="store_true", help="Disable OADT dynamic thresholding.")
    parser.add_argument("--no-ocm", action="store_true", help="Disable OCM velocity direction cost.")
    parser.add_argument("--no-oru", action="store_true", help="Disable ORU virtual replay.")
    parser.add_argument("--no-ocr", action="store_true", help="Disable Stage-3 OCR recovery.")
    parser.add_argument("--no-diou", action="store_true", help="Disable Scale-Modulated DIoU.")
    parser.add_argument("--no-cmc", action="store_true", help="Disable Sparse Optical Flow CMC.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    source: int | str = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {args.input}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if args.detector == "yolox":
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError(
                f"YOLOX ONNX weights not found at {model_path}. "
                "Provide --model <path.onnx> or use --detector hog."
            )
        detector = ONNXYOLOXDetector(
            model_path=model_path,
            score_thresh=args.low_thresh,
            nms_thresh=args.nms_thresh,
            target_classes=parse_classes(args.classes),
        )
    else:
        detector = OpenCVHOGPersonDetector(score_thresh=args.low_thresh, nms_thresh=args.nms_thresh)

    tracker = build_tracker(args)

    writer = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    trails: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    mot_records: Dict[int, List[Tuple[int, np.ndarray, float]]] = {}
    unique_ids = set()

    frame_idx = 0
    det_time = 0.0
    trk_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            t0 = time.perf_counter()
            dets = detector.detect(frame)
            det_time += time.perf_counter() - t0

            t1 = time.perf_counter()
            tracks = tracker.update(dets, frame=frame)
            trk_time += time.perf_counter() - t1

            frame_rows: List[Tuple[int, np.ndarray, float]] = []
            for t in tracks:
                b = t.tlbr
                tid = t.track_id
                unique_ids.add(tid)
                frame_rows.append((tid, b, t.score))
                if args.trail_len > 0:
                    cx = int(round(0.5 * (b[0] + b[2])))
                    cy = int(round(b[3]))
                    trails[tid].append((cx, cy))
                    if len(trails[tid]) > args.trail_len:
                        trails[tid] = trails[tid][-args.trail_len :]

            mot_records[frame_idx] = frame_rows

            if writer is not None:
                banner = (
                    f"{args.tracker} | Frame {frame_idx:04d} | Active: {len(frame_rows)} "
                    f"| Unique IDs: {len(unique_ids)}"
                )
                vis = draw_tracks_on_frame(frame, frame_rows, trails=trails, banner_text=banner)
                writer.write(vis)

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if args.save_mot:
        save_mot_results(args.save_mot, mot_records)

    det_fps = frame_idx / max(det_time, 1e-6)
    trk_fps = frame_idx / max(trk_time, 1e-6)
    e2e_fps = frame_idx / max(det_time + trk_time, 1e-6)

    print(
        f"Processed {frame_idx} frames ({width}x{height}) with [{args.tracker}] + [{args.detector}]\n"
        f"  Unique Track IDs : {len(unique_ids)}\n"
        f"  Detector FPS     : {det_fps:.1f} FPS\n"
        f"  Tracker-only FPS : {trk_fps:.1f} FPS\n"
        f"  End-to-End FPS   : {e2e_fps:.1f} FPS"
    )
    if args.output:
        print(f"  Saved video      : {args.output}")
    if args.save_mot:
        print(f"  Saved MOT tracks : {args.save_mot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
