"""Real-World Pedestrian Video Evaluation using Pretrained YOLOX-Nano ONNX.

Runs ByteTrack's native detector family (Megvii YOLOX-Nano ONNX via onnxruntime)
on the real PETS2009 pedestrian surveillance video (OpenCV's official vtest.avi)
under two conditions:
  1. Native PETS2009 video (real pedestrian crossings & occlusions)
  2. Perturbed PETS2009 video (simulated handheld camera shake + periodic dim-light
     exposure drop applied directly to real video pixels before YOLOX inference!)

Compares ByteTrack, OC-SORT, and HA-ByteTrack on identical real YOLOX detections,
measuring real CPU inference + tracking FPS, total track IDs spawned, mean track
lifespan, track fragmentation stability, and generating:
  - results/real_video_stats.json
  - results/real_video_comparison.mp4 (side-by-side ByteTrack vs HA-ByteTrack)
  - paper/figures/fig_real_video_qualitative.png (publication keyframe panel)
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ha_bytetrack import ByteTrackTracker, HAByteTrack, HAByteTrackConfig, OCSORTTracker
from ha_bytetrack.detector import ONNXYOLOXDetector, OpenCVHOGPersonDetector
from ha_bytetrack.mot_io import draw_tracks_on_frame


def apply_real_camera_and_light_perturbation(
    frame: np.ndarray, frame_idx: int
) -> np.ndarray:
    """Apply realistic handheld camera shake/pan and periodic dim-lighting to a real video frame."""
    h, w = frame.shape[:2]
    # Smooth pan + handheld jitter + periodic jolt
    dx = 12.0 * np.sin(frame_idx * 0.14) + 5.0 * np.cos(frame_idx * 0.43)
    dy = 6.0 * np.cos(frame_idx * 0.11) + 3.0 * np.sin(frame_idx * 0.37)
    if frame_idx % 35 == 0:
        dx += 16.0 if (frame_idx // 35) % 2 == 0 else -16.0
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # Periodic dim/low-contrast exposure windows (frames 60-115 and 170-225)
    if (60 <= frame_idx <= 115) or (170 <= frame_idx <= 225):
        warped = np.clip(warped.astype(np.float32) * 0.52 + 8.0, 0, 255).astype(np.uint8)
    return warped


def evaluate_on_video(
    frames: List[np.ndarray],
    detections_per_frame: List[np.ndarray],
    save_side_by_side_video: Path | None = None,
    fps_video: float = 15.0,
) -> Tuple[dict, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Run ByteTrack, OC-SORT, and HA-ByteTrack on identical real detections."""
    trackers = {
        "ByteTrack": ByteTrackTracker(),
        "OC-SORT": OCSORTTracker(),
        "HA-ByteTrack": HAByteTrack(HAByteTrackConfig()),
    }

    stats_out: Dict[str, dict] = {}
    vis_snapshots: Dict[int, Dict[str, np.ndarray]] = defaultdict(dict)
    keyframe_indices = {45, 95, 160, 220}

    writer = None
    if save_side_by_side_video is not None and frames:
        fh, fw = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        save_side_by_side_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_side_by_side_video), fourcc, fps_video, (fw * 2, fh))

    # Run all trackers frame-by-frame
    trails: Dict[str, Dict[int, List[Tuple[int, int]]]] = {
        k: defaultdict(list) for k in trackers
    }
    track_lifespans: Dict[str, Dict[int, List[int]]] = {
        k: defaultdict(list) for k in trackers
    }
    track_times: Dict[str, float] = {k: 0.0 for k in trackers}
    total_active_boxes: Dict[str, int] = {k: 0 for k in trackers}

    for idx, (frame, dets) in enumerate(zip(frames, detections_per_frame), start=1):
        rendered_pair = {}
        for name, trk in trackers.items():
            t0 = time.perf_counter()
            active = trk.update(dets, frame=frame)
            track_times[name] += time.perf_counter() - t0

            draw_list = []
            for t in active:
                b = t.tlbr
                tid = t.track_id
                cx = int(round(0.5 * (b[0] + b[2])))
                cy = int(round(b[3]))
                trails[name][tid].append((cx, cy))
                if len(trails[name][tid]) > 25:
                    trails[name][tid] = trails[name][tid][-25:]
                track_lifespans[name][tid].append(idx)
                draw_list.append((tid, b, t.score))
                total_active_boxes[name] += 1

            if (writer is not None or idx in keyframe_indices) and name in ("ByteTrack", "HA-ByteTrack"):
                n_unique = len(track_lifespans[name])
                banner = f"{name} | Frame {idx:03d} | Active: {len(draw_list)} | Unique IDs: {n_unique}"
                vis = draw_tracks_on_frame(frame, draw_list, trails=trails[name], banner_text=banner)
                rendered_pair[name] = vis
                if idx in keyframe_indices:
                    vis_snapshots[idx][name] = vis

        if writer is not None and "ByteTrack" in rendered_pair and "HA-ByteTrack" in rendered_pair:
            combined = np.hstack([rendered_pair["ByteTrack"], rendered_pair["HA-ByteTrack"]])
            writer.write(combined)

    if writer is not None:
        writer.release()

    n_frames = len(frames)
    for name in trackers:
        spans = track_lifespans[name]
        unique_ids = len(spans)
        lengths = [len(v) for v in spans.values()] if spans else [0]
        # Count gaps (fragmentations) within each track ID
        internal_gaps = 0
        for f_list in spans.values():
            for a, b in zip(f_list[:-1], f_list[1:]):
                if b - a > 1:
                    internal_gaps += 1
        long_tracks = sum(1 for L in lengths if L >= 30)
        short_fragments = sum(1 for L in lengths if L < 10)
        trk_fps = n_frames / max(track_times[name], 1e-6)

        stats_out[name] = {
            "frames": n_frames,
            "unique_track_ids": int(unique_ids),
            "mean_track_length_frames": round(float(np.mean(lengths)), 2),
            "median_track_length_frames": round(float(np.median(lengths)), 2),
            "max_track_length_frames": int(np.max(lengths)),
            "long_tracks_ge30": int(long_tracks),
            "short_fragments_lt10": int(short_fragments),
            "internal_recovery_bridges": int(internal_gaps),
            "avg_active_tracks_per_frame": round(total_active_boxes[name] / max(n_frames, 1), 2),
            "tracker_only_fps": round(float(trk_fps), 1),
        }

    return stats_out, vis_snapshots


def main() -> None:
    video_path = ROOT / "data" / "real_demo" / "vtest.avi"
    model_path = ROOT / "data" / "real_demo" / "yolox_nano.onnx"
    out_res = ROOT / "results"
    out_figs = ROOT / "results" / "plots"
    out_res.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Real video not found at {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    native_frames: List[np.ndarray] = []
    max_frames = 260
    while len(native_frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        native_frames.append(frame)
    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 15.0
    cap.release()
    print(f"Loaded real PETS2009 video ({video_path.name}): {len(native_frames)} frames @ {native_frames[0].shape[1]}x{native_frames[0].shape[0]}")

    if model_path.exists():
        detector = ONNXYOLOXDetector(model_path, score_thresh=0.10, nms_thresh=0.45, target_classes=(0,))
        detector_name = "YOLOX-Nano (ONNX Runtime CPU)"
    else:
        detector = OpenCVHOGPersonDetector(score_thresh=0.10)
        detector_name = "OpenCV HOG+SVM (CPU)"

    # 1) Detect on Native PETS2009 video
    print(f"Running {detector_name} on Native PETS2009 video...")
    t0 = time.perf_counter()
    native_dets = [detector.detect(f) for f in native_frames]
    det_time_native = time.perf_counter() - t0
    det_fps_native = len(native_frames) / max(det_time_native, 1e-6)
    avg_dets_native = float(np.mean([len(d) for d in native_dets]))
    low_score_ratio_native = float(
        np.mean([np.sum((d[:, 4] >= 0.10) & (d[:, 4] < 0.50)) for d in native_dets])
        / max(avg_dets_native, 1e-6)
    )

    stats_native, snaps_native = evaluate_on_video(
        native_frames,
        native_dets,
        save_side_by_side_video=out_res / "pets2009_native_comparison.mp4",
        fps_video=fps_vid,
    )

    # 2) Detect on Perturbed (Camera Shake + Dim Lighting) PETS2009 video
    print(f"Running {detector_name} on Perturbed (Camera Shake + Dim Light) PETS2009 video...")
    perturbed_frames = [
        apply_real_camera_and_light_perturbation(f, i)
        for i, f in enumerate(native_frames, start=1)
    ]
    t1 = time.perf_counter()
    perturbed_dets = [detector.detect(f) for f in perturbed_frames]
    det_time_pert = time.perf_counter() - t1
    det_fps_pert = len(perturbed_frames) / max(det_time_pert, 1e-6)
    avg_dets_pert = float(np.mean([len(d) for d in perturbed_dets]))
    low_score_ratio_pert = float(
        np.mean([np.sum((d[:, 4] >= 0.10) & (d[:, 4] < 0.50)) for d in perturbed_dets])
        / max(avg_dets_pert, 1e-6)
    )

    stats_pert, snaps_pert = evaluate_on_video(
        perturbed_frames,
        perturbed_dets,
        save_side_by_side_video=out_res / "pets2009_perturbed_comparison.mp4",
        fps_video=fps_vid,
    )

    # Save a clean 2x2 qualitative comparison figure (Native & Perturbed keyframes)
    chosen = []
    for label, snaps, fidx in [
        ("Native PETS2009 (Frame 95)", snaps_native, 95),
        ("Perturbed Shake+Dim PETS2009 (Frame 95)", snaps_pert, 95),
        ("Perturbed Shake+Dim PETS2009 (Frame 220)", snaps_pert, 220),
    ]:
        if fidx in snaps and "ByteTrack" in snaps[fidx] and "HA-ByteTrack" in snaps[fidx]:
            pair = np.hstack([snaps[fidx]["ByteTrack"], snaps[fidx]["HA-ByteTrack"]])
            # Add a crisp white separator between left (ByteTrack) and right (HA-ByteTrack)
            mid = pair.shape[1] // 2
            pair[:, mid - 2 : mid + 2] = (255, 255, 255)
            chosen.append(pair)

    if chosen:
        # Stack rows vertically with thin white divider
        sep = np.full((6, chosen[0].shape[1], 3), 255, dtype=np.uint8)
        grid = chosen[0]
        for row_img in chosen[1:]:
            grid = np.vstack([grid, sep, row_img])
        cv2.imwrite(str(out_figs / "fig6_real_video_qualitative.png"), grid)

    real_payload = {
        "video": "PETS2009-S2L1 (OpenCV vtest.avi)",
        "resolution": [int(native_frames[0].shape[1]), int(native_frames[0].shape[0])],
        "num_frames": len(native_frames),
        "detector": detector_name,
        "native": {
            "detector_fps_cpu": round(det_fps_native, 2),
            "avg_detections_per_frame": round(avg_dets_native, 2),
            "low_score_det_fraction": round(low_score_ratio_native, 3),
            "trackers": stats_native,
        },
        "perturbed_shake_dim": {
            "detector_fps_cpu": round(det_fps_pert, 2),
            "avg_detections_per_frame": round(avg_dets_pert, 2),
            "low_score_det_fraction": round(low_score_ratio_pert, 3),
            "trackers": stats_pert,
        },
    }
    (out_res / "real_video_stats.json").write_text(
        json.dumps(real_payload, indent=2), encoding="utf-8"
    )

    print("\n=== REAL-WORLD PETS2009 VIDEO EVALUATION SUMMARY ===")
    print(f"Detector: {detector_name} | Native Det FPS (CPU): {det_fps_native:.1f} FPS | Avg Dets/frame: {avg_dets_native:.2f}")
    print("\n-- Native PETS2009 --")
    for name, s in stats_native.items():
        print(
            f"  {name:14s}: Unique IDs={s['unique_track_ids']:3d} | MeanLen={s['mean_track_length_frames']:5.1f}f "
            f"| ShortFrags(<10f)={s['short_fragments_lt10']:2d} | Active/f={s['avg_active_tracks_per_frame']:4.2f} | TrkFPS={s['tracker_only_fps']:6.1f}"
        )
    print("\n-- Perturbed PETS2009 (Camera Shake + Dim Lighting) --")
    for name, s in stats_pert.items():
        print(
            f"  {name:14s}: Unique IDs={s['unique_track_ids']:3d} | MeanLen={s['mean_track_length_frames']:5.1f}f "
            f"| ShortFrags(<10f)={s['short_fragments_lt10']:2d} | Active/f={s['avg_active_tracks_per_frame']:4.2f} | TrkFPS={s['tracker_only_fps']:6.1f}"
        )


if __name__ == "__main__":
    main()
