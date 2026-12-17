"""Multi-Regime MOT Stress-Test Benchmark Suite (MOTChallenge Format).

Generates 6 physically grounded, challenging Multi-Object Tracking benchmark
regimes in standard MOTChallenge format (gt.txt, det.txt, seqinfo.ini) plus
optional rendered textured video frames for pixel-based Camera Motion
Compensation (Sparse Optical Flow CMC):

  S1_LinearCrowd     - Smooth bidirectional pedestrian corridor (MOT17-like)
  S2_HeavyOcclusion  - Dense crowd choke-point with frequent partial/full occlusions (MOT20-like)
  S3_NonLinearMotion - Curved arcs, sinusoidal weaving, abrupt turns & swaps (DanceTrack-like)
  S4_MovingCamera    - Continuous pan, handheld jitter, and sudden jolts with real textured frames
  S5_LowLightFlicker - Periodic illumination drops shifting detector confidences below static tau_high
  S6_CombinedExtreme - All hazards simultaneously (occlusions + turns + moving camera + low light)

All sequences are strictly deterministic per (regime, seed) and use realistic
YOLOX-like detection modeling: visibility-dependent score attenuation, partial-
occlusion box shrinkage/jitter, full-occlusion drop-outs, and cluttered FPs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class SequenceSpec:
    name: str
    description: str
    num_frames: int = 300
    width: int = 1280
    height: int = 720
    fps: int = 30
    num_objects: int = 20
    nonlinear_motion: bool = False
    heavy_occlusion: bool = False
    moving_camera: bool = False
    low_light_flicker: bool = False
    fp_rate_per_frame: float = 0.8
    render_frames: bool = False


BENCHMARK_SPECS: List[SequenceSpec] = [
    SequenceSpec(
        name="S1_LinearCrowd",
        description="Smooth bidirectional linear pedestrian corridor (MOT17-like)",
        num_frames=300,
        num_objects=22,
        nonlinear_motion=False,
        heavy_occlusion=False,
        moving_camera=False,
        low_light_flicker=False,
        fp_rate_per_frame=0.6,
        render_frames=False,
    ),
    SequenceSpec(
        name="S2_HeavyOcclusion",
        description="Dense crowd crossings & static pillars with severe partial/full occlusions (MOT20-like)",
        num_frames=300,
        num_objects=30,
        nonlinear_motion=False,
        heavy_occlusion=True,
        moving_camera=False,
        low_light_flicker=False,
        fp_rate_per_frame=1.2,
        render_frames=False,
    ),
    SequenceSpec(
        name="S3_NonLinearMotion",
        description="Curved paths, abrupt reversals, and crossing swaps during brief occlusion (DanceTrack-like)",
        num_frames=300,
        num_objects=18,
        nonlinear_motion=True,
        heavy_occlusion=False,
        moving_camera=False,
        low_light_flicker=False,
        fp_rate_per_frame=0.8,
        render_frames=False,
    ),
    SequenceSpec(
        name="S4_MovingCamera",
        description="Handheld pan, tremor, and abrupt camera jolts with textured video frames for optical-flow CMC",
        num_frames=300,
        num_objects=18,
        nonlinear_motion=False,
        heavy_occlusion=False,
        moving_camera=True,
        low_light_flicker=False,
        fp_rate_per_frame=0.8,
        render_frames=True,
    ),
    SequenceSpec(
        name="S5_LowLightFlicker",
        description="Periodic illumination/blur windows shifting true detection scores below static thresholds",
        num_frames=300,
        num_objects=20,
        nonlinear_motion=False,
        heavy_occlusion=False,
        moving_camera=False,
        low_light_flicker=True,
        fp_rate_per_frame=1.1,
        render_frames=False,
    ),
    SequenceSpec(
        name="S6_CombinedExtreme",
        description="Compound challenge: non-linear motion + dense occlusion + moving camera + illumination drops",
        num_frames=300,
        num_objects=24,
        nonlinear_motion=True,
        heavy_occlusion=True,
        moving_camera=True,
        low_light_flicker=True,
        fp_rate_per_frame=1.4,
        render_frames=True,
    ),
]


@dataclass
class GeneratedSequence:
    spec: SequenceSpec
    gt_by_frame: Dict[int, np.ndarray]   # frame -> (M, 6) [id, x1, y1, x2, y2, 1.0]
    det_by_frame: Dict[int, np.ndarray]  # frame -> (N, 5) [x1, y1, x2, y2, score]
    frames: Optional[Dict[int, np.ndarray]] = None  # frame -> BGR image (if rendered)
    camera_shifts: Optional[Dict[int, Tuple[float, float]]] = None


def _box_intersection_area(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], others[:, 0])
    yy1 = np.maximum(box[1], others[:, 1])
    xx2 = np.minimum(box[2], others[:, 2])
    yy2 = np.minimum(box[3], others[:, 3])
    return np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)


def _create_textured_canvas(width: int, height: int, seed: int) -> np.ndarray:
    """Create a rich, realistic high-texture background canvas larger than viewport for camera panning."""
    rng = np.random.default_rng(seed + 9999)
    pad = 420
    cw, ch = width + 2 * pad, height + 2 * pad
    canvas = np.full((ch, cw, 3), 135, dtype=np.uint8)

    # Subtle urban pavement gradient
    yy = np.linspace(0, 1, ch)[:, None]
    canvas[:, :, 0] = np.clip(115 + 35 * yy, 0, 255).astype(np.uint8)
    canvas[:, :, 1] = np.clip(122 + 30 * yy, 0, 255).astype(np.uint8)
    canvas[:, :, 2] = np.clip(128 + 25 * yy, 0, 255).astype(np.uint8)

    if cv2 is not None:
        # Draw textured architectural tiles, sidewalk stones, landmarks, and fine grain
        for x in range(0, cw, 64):
            cv2.line(canvas, (x, 0), (x, ch), (105, 110, 115), 1)
        for y in range(0, ch, 48):
            cv2.line(canvas, (0, y), (cw, y), (108, 112, 116), 1)

        # High-contrast corner landmarks (plenty of Shi-Tomasi keypoints for optical flow)
        for _ in range(450):
            rx = int(rng.integers(20, cw - 20))
            ry = int(rng.integers(20, ch - 20))
            rw = int(rng.integers(8, 28))
            rh = int(rng.integers(8, 28))
            col = tuple(int(c) for c in rng.integers(60, 210, size=3))
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), col, -1)
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (40, 45, 50), 1)

        # Fine Gaussian sensor texture
        noise = rng.normal(0, 8.0, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return canvas


def generate_sequence(
    spec: SequenceSpec,
    seed: int = 42,
    force_render: bool = False,
) -> GeneratedSequence:
    """Generate a deterministic multi-object tracking sequence according to spec."""
    rng = np.random.default_rng(seed)
    W, H = spec.width, spec.height
    T = spec.num_frames

    # Initialize synthetic pedestrians in world coordinates
    # Each object has: id, birth, death, x, y, vx, vy, base_h, aspect, color, motion params
    objects = []
    for i in range(spec.num_objects):
        oid = i + 1
        # Stagger entry slightly; most objects live 180-300 frames
        birth = 1 if i < int(spec.num_objects * 0.65) else int(rng.integers(1, max(2, T // 3)))
        death = T if i < int(spec.num_objects * 0.75) else int(rng.integers(min(T, birth + 110), T + 1))

        if spec.heavy_occlusion:
            # Concentrated crossing corridors around central zone so occlusions are frequent
            side = i % 4
            if side == 0:
                x = float(rng.uniform(120, 380))
                y = float(rng.uniform(220, 560))
                vx = float(rng.uniform(2.5, 4.8))
                vy = float(rng.uniform(-0.8, 0.8))
            elif side == 1:
                x = float(rng.uniform(900, 1160))
                y = float(rng.uniform(220, 560))
                vx = float(rng.uniform(-4.8, -2.5))
                vy = float(rng.uniform(-0.8, 0.8))
            elif side == 2:
                x = float(rng.uniform(350, 930))
                y = float(rng.uniform(180, 320))
                vx = float(rng.uniform(-1.5, 1.5))
                vy = float(rng.uniform(1.4, 2.8))
            else:
                x = float(rng.uniform(350, 930))
                y = float(rng.uniform(460, 620))
                vx = float(rng.uniform(-1.5, 1.5))
                vy = float(rng.uniform(-2.8, -1.4))
        else:
            x = float(rng.uniform(100, W - 100))
            y = float(rng.uniform(180, H - 90))
            speed = float(rng.uniform(3.0, 6.2) if spec.nonlinear_motion else rng.uniform(2.2, 4.8))
            angle = float(rng.uniform(0, 2 * np.pi))
            vx = speed * np.cos(angle)
            vy = speed * np.sin(angle) * 0.55

        aspect = float(rng.uniform(0.38, 0.48))
        # Nonlinear turning schedule
        turn_freq = float(rng.uniform(0.05, 0.11))
        turn_phase = float(rng.uniform(0, 2 * np.pi))
        turn_amp = float(rng.uniform(0.08, 0.17))
        if T > 70:
            reversal_frames = sorted(rng.choice(np.arange(35, T - 25), size=3, replace=False).tolist())
        else:
            reversal_frames = []
        color = tuple(int(c) for c in rng.integers(35, 225, size=3))

        objects.append(
            {
                "id": oid,
                "birth": birth,
                "death": death,
                "x": x,
                "y": y,
                "vx": vx,
                "vy": vy,
                "aspect": aspect,
                "turn_freq": turn_freq,
                "turn_phase": turn_phase,
                "turn_amp": turn_amp,
                "reversal_frames": set(reversal_frames),
                "color": color,
                "forced_occ_until": -1,
            }
        )

    # Static architectural occluder pillars for S2_HeavyOcclusion / S6_CombinedExtreme
    static_pillars: List[np.ndarray] = []
    if spec.heavy_occlusion:
        static_pillars = [
            np.array([470.0, 220.0, 525.0, 640.0]),
            np.array([755.0, 200.0, 810.0, 650.0]),
        ]

    # Precompute camera trajectory (cumulative offset from center of canvas)
    cam_x = np.zeros(T + 1, dtype=np.float64)
    cam_y = np.zeros(T + 1, dtype=np.float64)
    if spec.moving_camera:
        for t in range(1, T + 1):
            # Smooth panning + handheld tremor + periodic sharp camera jolts
            dx = 3.2 * np.cos(2 * np.pi * t / 110.0) + float(rng.normal(0.0, 3.8))
            dy = 1.6 * np.sin(2 * np.pi * t / 75.0) + float(rng.normal(0.0, 2.4))
            if t % 38 == 0:
                dx += float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 32.0))
                dy += float(rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 16.0))
            cam_x[t] = np.clip(cam_x[t - 1] + dx, -340.0, 340.0)
            cam_y[t] = np.clip(cam_y[t - 1] + dy, -220.0, 220.0)

    # Low-light / motion-blur windows for S5_LowLightFlicker & S6_CombinedExtreme
    def illumination_drop(frame_id: int) -> float:
        if not spec.low_light_flicker:
            return 0.0
        # Three severe dim/blur episodes + subtle continuous variation
        drop = 0.04 * (0.5 + 0.5 * np.sin(frame_id * 0.08))
        for start, end, mag in [(45, 95, 0.30), (140, 195, 0.34), (230, 275, 0.28)]:
            if start <= frame_id <= end:
                # Smooth ramp in/out over 5 frames
                ramp = min(1.0, (frame_id - start + 1) / 5.0, (end - frame_id + 1) / 5.0)
                drop = max(drop, mag * ramp)
        return float(drop)

    do_render = (spec.render_frames or force_render) and (cv2 is not None)
    canvas = _create_textured_canvas(W, H, seed) if do_render else None
    pad = 420

    gt_by_frame: Dict[int, np.ndarray] = {}
    det_by_frame: Dict[int, np.ndarray] = {}
    frames_out: Optional[Dict[int, np.ndarray]] = {} if do_render else None
    camera_shifts: Dict[int, Tuple[float, float]] = {}

    for t in range(1, T + 1):
        # Frame-to-frame camera shift applied to world-to-image projection
        shift_x = cam_x[t]
        shift_y = cam_y[t]
        camera_shifts[t] = (
            float(cam_x[t] - cam_x[t - 1]),
            float(cam_y[t] - cam_y[t - 1]),
        )

        # 1) Advance object world states
        active_gt_records = []
        for obj in objects:
            if t < obj["birth"] or t > obj["death"]:
                continue

            if t > obj["birth"]:
                if spec.nonlinear_motion:
                    # Continuous curved steering + abrupt direction changes (DanceTrack-like)
                    ang_delta = obj["turn_amp"] * np.sin(t * obj["turn_freq"] + obj["turn_phase"])
                    ca, sa = np.cos(ang_delta), np.sin(ang_delta)
                    nvx = ca * obj["vx"] - sa * obj["vy"]
                    nvy = sa * obj["vx"] + ca * obj["vy"]
                    obj["vx"], obj["vy"] = nvx, nvy

                    if t in obj["reversal_frames"]:
                        # Sharp 110-165 deg turn + brief 4-6 frame crossing/occlusion window
                        rev_ang = float(rng.uniform(1.9, 2.8) * rng.choice([-1.0, 1.0]))
                        cr, sr = np.cos(rev_ang), np.sin(rev_ang)
                        obj["vx"], obj["vy"] = (
                            cr * obj["vx"] - sr * obj["vy"],
                            sr * obj["vx"] + cr * obj["vy"],
                        )
                        obj["forced_occ_until"] = t + int(rng.integers(3, 7))
                else:
                    # Gentle random walk perturbation
                    obj["vx"] += float(rng.normal(0.0, 0.08))
                    obj["vy"] += float(rng.normal(0.0, 0.05))
                    spd = float(np.hypot(obj["vx"], obj["vy"]))
                    if spd > 5.5:
                        obj["vx"] *= 5.5 / spd
                        obj["vy"] *= 5.5 / spd

                obj["x"] += obj["vx"]
                obj["y"] += obj["vy"]

                # Reflect smoothly at world margins so targets remain in scene
                if obj["x"] < 70 or obj["x"] > W - 70:
                    obj["vx"] = -obj["vx"]
                    obj["x"] = float(np.clip(obj["x"], 70, W - 70))
                if obj["y"] < 150 or obj["y"] > H - 70:
                    obj["vy"] = -obj["vy"]
                    obj["y"] = float(np.clip(obj["y"], 150, H - 70))

            # Project to image coordinates using camera offset
            img_cx = obj["x"] - shift_x * 0.45
            img_cy = obj["y"] - shift_y * 0.45

            # Perspective scaling: lower y -> closer to camera -> taller box
            depth_ratio = np.clip((img_cy - 100.0) / (H - 100.0), 0.0, 1.0)
            bh = 72.0 + 96.0 * depth_ratio
            bw = bh * obj["aspect"]

            x1 = img_cx - bw / 2.0
            y1 = img_cy - bh / 2.0
            x2 = img_cx + bw / 2.0
            y2 = img_cy + bh / 2.0

            # Keep if center is inside viewport
            if 10 <= img_cx <= W - 10 and 20 <= img_cy <= H - 10:
                box = np.array(
                    [
                        np.clip(x1, 0, W - 2),
                        np.clip(y1, 0, H - 2),
                        np.clip(x2, 2, W - 1),
                        np.clip(y2, 2, H - 1),
                    ],
                    dtype=np.float64,
                )
                if (box[2] - box[0]) >= 12 and (box[3] - box[1]) >= 24:
                    active_gt_records.append((obj, box))

        # Sort back-to-front by bottom y2 (depth order: larger y2 occludes smaller y2)
        active_gt_records.sort(key=lambda rec: rec[1][3])

        gt_rows = []
        det_rows = []
        illum_drop = illumination_drop(t)

        # Render textured background shifted by camera motion (before foreground drawing)
        frame_img = None
        if do_render and canvas is not None:
            ox = int(round(pad + shift_x * 0.45))
            oy = int(round(pad + shift_y * 0.45))
            frame_img = canvas[oy : oy + H, ox : ox + W].copy()
            if illum_drop > 0.05:
                # Visually darken frame during low-light windows
                scale_bright = max(0.45, 1.0 - 1.3 * illum_drop)
                frame_img = np.clip(frame_img.astype(np.float32) * scale_bright, 0, 255).astype(np.uint8)

        # 2) Compute physical visibility ratio & simulate YOLOX-like detections
        n_act = len(active_gt_records)
        all_boxes = (
            np.asarray([rec[1] for rec in active_gt_records], dtype=np.float64)
            if n_act > 0
            else np.empty((0, 4), dtype=np.float64)
        )

        for idx, (obj, box) in enumerate(active_gt_records):
            gt_rows.append([obj["id"], box[0], box[1], box[2], box[3], 1.0])

            # Draw pedestrian silhouette on rendered frame (in back-to-front depth order)
            if frame_img is not None and cv2 is not None:
                ix1, iy1, ix2, iy2 = [int(round(v)) for v in box]
                bw_i, bh_i = max(4, ix2 - ix1), max(8, iy2 - iy1)
                head_r = max(3, int(bw_i * 0.24))
                cx_i = (ix1 + ix2) // 2
                # Torso + legs
                cv2.rectangle(
                    frame_img,
                    (ix1 + int(bw_i * 0.12), iy1 + head_r * 2),
                    (ix2 - int(bw_i * 0.12), iy2),
                    obj["color"],
                    -1,
                )
                # Head
                cv2.circle(
                    frame_img,
                    (cx_i, iy1 + head_r + 1),
                    head_r,
                    (200, 180, 165),
                    -1,
                )

            # Calculate occlusion fraction from closer objects (higher index) & static pillars
            area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
            occluders = []
            if idx + 1 < n_act:
                occluders.append(all_boxes[idx + 1 :])
            if static_pillars:
                # Shift pillars with camera offset as world structures
                shifted_pillars = np.asarray(
                    [
                        [
                            p[0] - shift_x * 0.45,
                            p[1] - shift_y * 0.45,
                            p[2] - shift_x * 0.45,
                            p[3] - shift_y * 0.45,
                        ]
                        for p in static_pillars
                    ],
                    dtype=np.float64,
                )
                occluders.append(shifted_pillars)

            occ_ratio = 0.0
            if occluders:
                occ_boxes = np.vstack(occluders)
                inter = _box_intersection_area(box, occ_boxes)
                occ_ratio = float(np.clip(inter.sum() / area, 0.0, 1.0))

            # Forced brief full occlusion during rapid turns in S3/S6
            if t <= obj["forced_occ_until"]:
                occ_ratio = max(occ_ratio, 0.92)

            visibility = 1.0 - occ_ratio

            # Full occlusion => missed detection (FN)
            if visibility < 0.14:
                continue
            # Occasional random detector drop even when partially visible
            drop_prob = 0.015 + 0.35 * max(0.0, 0.40 - visibility)
            if rng.random() < drop_prob:
                continue

            # Realistic YOLOX confidence score: ~0.82 when clear, drops sharply under occlusion & low light
            base_conf = float(rng.normal(0.84, 0.055))
            if occ_ratio > 0.15:
                # Partial occlusion drops score into ByteTrack's [0.15, 0.50] zone!
                base_conf -= 0.72 * (occ_ratio ** 1.15)
            base_conf -= illum_drop
            conf = float(np.clip(base_conf, 0.11, 0.98))

            # Realistic bbox localization noise: clean at high conf, jittery/shrunk when occluded!
            bw_f = box[2] - box[0]
            bh_f = box[3] - box[1]
            jitter_scale = 0.025 + 0.18 * (occ_ratio ** 1.4) + 0.04 * illum_drop
            dx1 = float(rng.normal(0.0, jitter_scale * bw_f))
            dy1 = float(rng.normal(0.0, jitter_scale * bh_f))
            dx2 = float(rng.normal(0.0, jitter_scale * bw_f))
            dy2 = float(rng.normal(0.0, jitter_scale * bh_f))

            # Partial occlusion often shifts/crops the visible box slightly
            if occ_ratio > 0.30:
                crop_shift = float(rng.uniform(-0.18, 0.18)) * bw_f * occ_ratio
                dx1 += crop_shift
                dx2 += crop_shift * 0.5

            db = np.array(
                [
                    np.clip(box[0] + dx1, 0, W - 4),
                    np.clip(box[1] + dy1, 0, H - 4),
                    np.clip(box[2] + dx2, 4, W - 1),
                    np.clip(box[3] + dy2, 4, H - 1),
                ],
                dtype=np.float64,
            )
            if db[2] - db[0] < 8 or db[3] - db[1] < 16:
                continue
            det_rows.append([db[0], db[1], db[2], db[3], conf])

        # Draw static occluder pillars on top if rendered
        if frame_img is not None and cv2 is not None and static_pillars:
            for p in static_pillars:
                px1 = int(round(p[0] - shift_x * 0.45))
                py1 = int(round(p[1] - shift_y * 0.45))
                px2 = int(round(p[2] - shift_x * 0.45))
                py2 = int(round(p[3] - shift_y * 0.45))
                cv2.rectangle(frame_img, (px1, py1), (px2, py2), (58, 62, 68), -1)
                cv2.rectangle(frame_img, (px1, py1), (px2, py2), (35, 38, 42), 2)

        # 3) Inject realistic background false positives (mostly low/mid score, rare high score)
        n_fp = int(rng.poisson(spec.fp_rate_per_frame))
        for _ in range(n_fp):
            fx = float(rng.uniform(40, W - 90))
            fy = float(rng.uniform(140, H - 160))
            fh = float(rng.uniform(60, 140))
            fw = fh * float(rng.uniform(0.35, 0.55))
            # 82% of FPs are low-score clutter [0.12, 0.46], 18% medium-high [0.46, 0.68]
            if rng.random() < 0.82:
                fconf = float(rng.uniform(0.12, 0.46))
            else:
                fconf = float(rng.uniform(0.46, 0.68))
            det_rows.append([fx, fy, min(W - 1, fx + fw), min(H - 1, fy + fh), fconf])

        gt_by_frame[t] = (
            np.asarray(gt_rows, dtype=np.float64)
            if gt_rows
            else np.empty((0, 6), dtype=np.float64)
        )
        det_by_frame[t] = (
            np.asarray(det_rows, dtype=np.float64)
            if det_rows
            else np.empty((0, 5), dtype=np.float64)
        )
        if frames_out is not None and frame_img is not None:
            frames_out[t] = frame_img

    return GeneratedSequence(
        spec=spec,
        gt_by_frame=gt_by_frame,
        det_by_frame=det_by_frame,
        frames=frames_out,
        camera_shifts=camera_shifts,
    )


def export_sequence_mot_format(seq: GeneratedSequence, out_dir: str | Path) -> Path:
    """Export a GeneratedSequence to standard MOTChallenge directory layout."""
    seq_dir = Path(out_dir) / seq.spec.name
    (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
    (seq_dir / "det").mkdir(parents=True, exist_ok=True)

    # seqinfo.ini
    ini_text = (
        "[Sequence]\n"
        f"name={seq.spec.name}\n"
        "imDir=img1\n"
        f"frameRate={seq.spec.fps}\n"
        f"seqLength={seq.spec.num_frames}\n"
        f"imWidth={seq.spec.width}\n"
        f"imHeight={seq.spec.height}\n"
        "imExt=.jpg\n"
    )
    (seq_dir / "seqinfo.ini").write_text(ini_text, encoding="utf-8")

    # gt/gt.txt
    with (seq_dir / "gt" / "gt.txt").open("w", encoding="utf-8") as fg:
        for fid, rows in sorted(seq.gt_by_frame.items()):
            for r in rows:
                tid, x1, y1, x2, y2 = int(r[0]), r[1], r[2], r[3], r[4]
                fg.write(f"{fid},{tid},{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},1,1,1.0\n")

    # det/det.txt
    with (seq_dir / "det" / "det.txt").open("w", encoding="utf-8") as fd:
        for fid, rows in sorted(seq.det_by_frame.items()):
            for r in rows:
                x1, y1, x2, y2, sc = r[0], r[1], r[2], r[3], r[4]
                fd.write(f"{fid},-1,{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},{sc:.4f},-1,-1,-1\n")

    return seq_dir
