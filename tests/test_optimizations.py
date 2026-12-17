"""Tests for speed optimizations, static-camera auto-gate CMC, and preset configs."""

from __future__ import annotations

import numpy as np

from ha_bytetrack import HAByteTrack, HAByteTrackConfig, PRESET_CONFIGS
from ha_bytetrack.cmc import SparseOptFlowCMC
from ha_bytetrack.detector import _nms_xyxy, _suppress_closeup_person_limbs
from ha_bytetrack.track import STrack


def test_cmc_static_auto_gate_and_motion_recovery() -> None:
    rng = np.random.default_rng(123)
    # High-texture synthetic gray canvas (720x480)
    canvas = rng.integers(30, 225, size=(520, 760), dtype=np.uint8)
    # Smooth slightly so corners are crisp
    import cv2
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)

    frame_a = canvas[20:500, 20:740].copy()
    frame_a_same = frame_a.copy()
    # Shifted by (dx=-10, dy=+4) in image coordinates => camera panned (+10, -4)
    frame_b = canvas[24:504, 10:730].copy()

    cmc = SparseOptFlowCMC(static_diff_thresh=1.6)
    H0 = cmc.apply(frame_a)
    assert np.allclose(H0, np.eye(2, 3), atol=1e-6)

    # Identical frame should trigger static-camera auto-gate -> exact identity
    H_static = cmc.apply(frame_a_same)
    assert np.allclose(H_static, np.eye(2, 3), atol=1e-9)

    # Moving frame should bypass auto-gate and recover ~(+10, -4) translation
    H_moved = cmc.apply(frame_b)
    assert abs(H_moved[0, 2] - 10.0) < 1.5
    assert abs(H_moved[1, 2] - (-4.0)) < 1.5


def test_preset_configs_build_cleanly() -> None:
    assert len(PRESET_CONFIGS) == 5
    assert "Webcam (Close-Up)" in PRESET_CONFIGS
    for name, factory in PRESET_CONFIGS.items():
        cfg = factory()
        assert isinstance(cfg, HAByteTrackConfig), f"Preset {name} invalid"
        trk = HAByteTrack(cfg)
        out = trk.update(np.array([[100.0, 100.0, 150.0, 220.0, 0.9]]))
        assert isinstance(out, list)


def test_nested_subpart_nms_suppresses_arm_keeps_other_class_and_high_conf() -> None:
    # Snapshot geometry: body (#7, 0.87) encloses arm (#6, 0.14), plus cell phone (cls=67) and high-conf person
    boxes = np.array(
        [
            [40.0, 100.0, 625.0, 480.0],   # 0: full upper body (person)
            [340.0, 200.0, 635.0, 480.0],  # 1: nested arm/hand (person, ~96.6% contained inside body)
            [360.0, 220.0, 450.0, 340.0],  # 2: different class object inside body (e.g., cell phone)
            [420.0, 150.0, 560.0, 470.0],  # 3: high-confidence occluded second person (must be kept!)
        ],
        dtype=np.float64,
    )
    scores = np.array([0.87, 0.14, 0.40, 0.82], dtype=np.float64)
    class_ids = np.array([0, 0, 67, 0], dtype=int)

    keep = _nms_xyxy(
        boxes,
        scores,
        iou_thresh=0.45,
        class_ids=class_ids,
        contain_thresh=0.85,
        contain_score_ratio=0.65,
        contain_max_score=0.55,
    )
    assert 0 in keep
    assert 1 not in keep  # Nested weak arm must be suppressed
    assert 2 in keep      # Different-class object must be kept
    assert 3 in keep      # High-confidence overlapping person must be kept


def test_tracker_suppresses_nested_arm_identity() -> None:
    trk = HAByteTrack(PRESET_CONFIGS["Webcam (Close-Up)"]())
    body = [40.0, 100.0, 625.0, 480.0, 0.87]
    arm_init = [340.0, 200.0, 635.0, 480.0, 0.60]
    arm_low = [340.0, 200.0, 635.0, 480.0, 0.14]

    seen_ids = set()
    active_counts = []
    for f in range(1, 11):
        arm = arm_init if f <= 2 else arm_low
        dets = np.array([body, arm], dtype=np.float64)
        out = trk.update(dets)
        active_counts.append(len(out))
        for t in out:
            seen_ids.add(t.track_id)

    assert len(seen_ids) == 1
    assert active_counts[-1] == 1


def test_webcam_preset_suppresses_high_score_hand_keeps_held_doll() -> None:
    trk = HAByteTrack(PRESET_CONFIGS["Webcam (Close-Up)"]())
    body = [40.0, 100.0, 625.0, 480.0, 0.90, 0.0]       # person (0)
    hand = [340.0, 200.0, 635.0, 480.0, 0.72, 0.0]      # close-up hand misclassified as person (0)
    doll = [120.0, 220.0, 260.0, 400.0, 0.68, 77.0]     # held plush doll = teddy bear (77)

    for _ in range(8):
        out = trk.update(np.array([body, hand, doll], dtype=np.float64))

    classes = sorted(t.class_id for t in out)
    assert len(out) == 2
    assert classes == [0, 77]


def test_yolox_tiny_and_s_return_classes() -> None:
    from pathlib import Path
    import cv2
    from ha_bytetrack.detector import ONNXYOLOXDetector

    cap = cv2.VideoCapture("data/real_demo/vtest.avi")
    ok, frame = cap.read()
    cap.release()
    assert ok

    for model_name in ("yolox_tiny.onnx", "yolox_s.onnx"):
        p = Path("data/real_demo") / model_name
        assert p.exists(), f"Missing {p}"
        det = ONNXYOLOXDetector(p, score_thresh=0.10, target_classes=(0, 77))
        out5 = det.detect(frame, return_classes=False)
        out6 = det.detect(frame, return_classes=True)
        assert out5.shape[1] == 5
        assert out6.shape == (len(out5), 6)
        assert len(out6) >= 4
        assert set(out6[:, 5].astype(int).tolist()).issubset({0, 77})


def test_closeup_dual_arm_suppression_keeps_second_person_and_doll() -> None:
    boxes = np.array(
        [
            [140.0, 100.0, 500.0, 480.0],  # 0: dominant close-up center torso (person)
            [0.0, 170.0, 230.0, 478.0],    # 1: left arm sticking out left side (person)
            [410.0, 165.0, 640.0, 478.0],  # 2: right arm sticking out right side (person)
            [220.0, 240.0, 320.0, 400.0],  # 3: held plush doll (teddy bear, cls=77)
            [520.0, 40.0, 620.0, 240.0],   # 4: real background second person (not touching bottom)
        ],
        dtype=np.float64,
    )
    scores = np.array([0.90, 0.72, 0.74, 0.65, 0.84], dtype=np.float64)
    class_ids = np.array([0, 0, 0, 77, 0], dtype=int)

    # Close-up limb suppression (multi-person allowed): drops BOTH arms, keeps torso, doll, & background person
    keep_multi = _suppress_closeup_person_limbs(
        boxes, scores, class_ids, frame_h=480, frame_w=640, close_up_limb_suppression=True, max_persons=0
    )
    assert keep_multi == [0, 3, 4]

    # Single Person Lock (max_persons=1): keeps ONLY dominant torso + held doll
    keep_single = _suppress_closeup_person_limbs(
        boxes, scores, class_ids, frame_h=480, frame_w=640, close_up_limb_suppression=True, max_persons=1
    )
    assert keep_single == [0, 3]


def test_tracker_closeup_dual_arm_suppression() -> None:
    trk = HAByteTrack(PRESET_CONFIGS["Webcam (Close-Up)"]())
    dets = np.array(
        [
            [140.0, 100.0, 500.0, 480.0, 0.90, 0.0],  # center torso
            [0.0, 170.0, 230.0, 478.0, 0.72, 0.0],    # left arm
            [410.0, 165.0, 640.0, 478.0, 0.74, 0.0],  # right arm
        ],
        dtype=np.float64,
    )
    for _ in range(8):
        out = trk.update(dets)
    assert len(out) == 1
    assert out[0].class_id == 0


def test_strack_smooth_display_box() -> None:
    trk = STrack(np.array([100.0, 100.0, 50.0, 100.0]), score=0.9)
    from ha_bytetrack.kalman import NSAKalmanFilter
    kf = NSAKalmanFilter()
    trk.activate(kf, frame_id=1, track_id=1, force_active=True)
    trk.predict()
    trk.update(np.array([112.0, 100.0, 50.0, 100.0]), score=0.92, frame_id=2)
    raw = trk.tlbr
    smoothed = trk.display_tlbr(smooth=True)
    assert not np.allclose(raw, smoothed)
    assert np.allclose(trk.display_tlbr(smooth=False), raw)


def test_demo_videos_open_and_have_valid_frames() -> None:
    from pathlib import Path
    import cv2
    from ha_bytetrack.gui import DEMO_CATALOG

    assert len(DEMO_CATALOG) >= 6
    for label, path, _rec_target in DEMO_CATALOG:
        assert path.exists(), f"Missing demo video for {label}: {path}"
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened(), f"Failed to open {path}"
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None and frame.size > 0, f"Unreadable frame in {path}"


def test_yolov8_format_decoding_and_custom_class_safety() -> None:
    from ha_bytetrack.detector import ONNXYOLOXDetector

    # Construct an ONNXYOLOXDetector instance without disk I/O to verify YOLOv8/YOLO11 decode branch
    det = ONNXYOLOXDetector.__new__(ONNXYOLOXDetector)
    det.input_size = (640, 640)
    det.score_thresh = 0.25
    det.nms_thresh = 0.45
    det.target_classes = (0, 2, 7)  # Note: class 7 exceeds custom 3-class model -> must not crash!
    det.contain_thresh = 0.85
    det.contain_score_ratio = 0.65
    det.contain_max_score = 0.55
    det.close_up_limb_suppression = False
    det.max_persons = 0
    det.is_yolov8_format = True
    det.input_name = "images"
    det._padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    det._last_resized_hw = (0, 0)

    # Synthetic (1, 4 + 3, 2) custom 3-class YOLOv8/YOLO11 output tensor
    raw = np.zeros((1, 7, 2), dtype=np.float32)
    raw[0, :, 0] = [320.0, 240.0, 100.0, 200.0, 0.88, 0.05, 0.02]  # class 0 (person)
    raw[0, :, 1] = [120.0, 200.0, 80.0, 60.0, 0.04, 0.02, 0.81]    # class 2 (car)

    class _FakeSession:
        def run(self, _outputs, _feeds):
            return [raw]

    det.session = _FakeSession()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = det.detect(frame, return_classes=True)
    assert out.shape == (2, 6)
    assert sorted(out[:, 5].astype(int).tolist()) == [0, 2]


def test_calibrated_config_and_colab_notebook_valid() -> None:
    from pathlib import Path
    import nbformat

    cfg = HAByteTrackConfig.load_calibrated()
    assert isinstance(cfg, HAByteTrackConfig)
    assert 0.05 <= cfg.nsa_beta_min <= 1.0
    assert 0.0 <= cfg.diou_weight <= 1.0

    nb_path = Path("notebooks/train_custom_detector_colab.ipynb")
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 6
