# HA-ByteTrack: Hybrid Adaptive Multi-Object Tracking

An appearance-free, real-time Multi-Object Tracking (MOT) implementation extending [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack) with four modular upgrades designed for occlusions, non-linear motion, moving cameras, and low-light confidence shifts, paired with an eye-friendly Native Windows Desktop GUI and real open-source demo videos.

---

## Core Architecture

1. **Noise-Scale Adaptive Kalman Filter (`NSA-KF`)** (`src/ha_bytetrack/kalman.py`): scales measurement noise covariance nonlinearly with detection confidence ($\tilde{\mathbf{R}}_k = (\beta_{\min} + \alpha(1 - c_k)^\gamma)\mathbf{R}_k$) so noisy Stage-2 low-score rescues preserve tracks without corrupting velocity.
2. **Occlusion-Aware Dynamic Thresholding (`OADT`)** (`src/ha_bytetrack/ha_bytetrack.py`): adapts $\tau_{\text{high}}$ via scene-level EMA confidence tracking and local crowd-overlap modulation ($\rho_j$), paired with occlusion-suppressed track birth filtering and class-aware nested sub-part suppression.
3. **Observation-Centric Momentum, Recovery & Re-Update (`OCM / OCR / ORU`)** (`src/ha_bytetrack/matching.py`, `src/ha_bytetrack/track.py`): adds observation-based motion direction cost in Stage 1, Stage-3 last-observation recovery (`OCR`) for drifted tracks, and virtual trajectory replay (`ORU`) upon track re-activation.
4. **Scale-Modulated Distance-IoU (`DIoU`) & Sparse Optical Flow `CMC`** (`src/ha_bytetrack/matching.py`, `src/ha_bytetrack/cmc.py`): preserves geometric proximity gradients at zero overlap and warps Kalman states & observation buffers across moving cameras using masked Lucas-Kanade optical flow + RANSAC affine estimation with static-camera auto-gating.

---

## Installation

```powershell
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

---

## Quickstart

### 1. Launch the Eye-Friendly Native Windows GUI (Recommended)
Run the desktop studio in any of three ways:
```powershell
# Option A: Installed console entrypoint
ha-bytetrack-gui

# Option B: Direct Python launcher
python scripts/run_gui.py

# Option C: Double-click run_gui.bat in Windows Explorer
.\run_gui.bat
```
**GUI Features:**
- **Eye-Friendly Dual Themes**: Defaults to a calm **Soft Warm Light** palette (warm alabaster paper `#F4F3EE`, cream cards, soft charcoal text, calming sage teal accent) with a 1-click **Warm Dark** toggle (Nord-inspired `#1E222A` matte charcoal, zero pitch-black or neon glare).
- **Built-In Open-Source Demo Library**: Instantly pick from 6 real-camera CV benchmark videos with automatic first-frame preview and recommended target classes.
- **Plain-English Controls**: Choose `What to Track` (`People`, `People + Vehicles`, `Vehicles Only`, `All Objects (80 Classes)` — switchable live mid-video), `Speed & Quality` (`Balanced`, `High Accuracy`, `Max Speed`), `Compare Side-by-Side (ByteTrack vs Ours)`, `Show Motion Trails`, and `Save Tracked Video (.mp4)`.
- **Interactive Timeline Scrubber**: Click or drag along the playback bar to jump anywhere in a video, save screenshots (`results/snapshots/`), or open the saved files folder.
- **Collapsible Technical Settings & Custom Model Loader**: Expand `▸ Technical Settings & Custom Model` to tune tracker presets, confidence threshold, ablation toggles, or load any custom-trained **YOLOX / YOLOv8 / YOLO11 `.onnx`** detector.

### 2. Included Real Open-Source Demo Videos (`data/demo_videos/`)
All demo videos are real-camera open-source computer vision benchmark/training videos (zero AI-generated footage):

| Demo Name in GUI | File | Resolution & Length | Open-Source Origin |
| :--- | :--- | :---: | :--- |
| **Palace Crowd (ByteTrack Official)** | `data/demo_videos/palace_crowd.mp4` | 1280×720, 329 frames @ 30 FPS | [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack) |
| **Street: People, Bikes & Cars** | `data/demo_videos/street_people_cars_bikes.mp4` | 768×432, 647 frames @ 12 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| **Indoor People Walking** | `data/demo_videos/indoor_people_walking.mp4` | 768×432, 596 frames @ 12 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| **Highway & Parking Cars** | `data/demo_videos/traffic_cars.mp4` | 768×432, 377 frames @ 12.5 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| **Retail Store Shoppers** | `data/demo_videos/retail_store_shoppers.mp4` | 720×404, 3921 frames @ 59.9 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| **PETS2009 Courtyard** | `data/demo_videos/pets2009_courtyard.avi` | 768×576, 795 frames @ 10 FPS | [OpenCV / PETS2009 Benchmark](https://github.com/opencv/opencv_extra) |

### 3. Model Calibration & Custom GPU Detector Training
- **All-Around Tracker Calibration (CPU)**: `scripts/tune_tracker.py` calibrates `HA-ByteTrack` parameters across all 6 MOT regimes and validates on held-out sequences (`seed=101`), saving learned weights to `data/learned_tracker_config.json` (auto-loaded by `HAByteTrackConfig.load_calibrated()` in both GUI and CLI):
  - **Unseen Validation Before -> After**: `HOTA 75.18% -> 76.11% (+0.93%)`, `IDF1 82.29% -> 83.77% (+1.48%)`, `AssA 68.53% -> 69.95% (+1.41%)`, `MOTA 89.20% -> 89.47%`, `IDSW 94 -> 87 (-7.4%)`.
- **Bundled Pretrained ONNX Detectors** (`data/real_demo/`):
  - `yolox_nano.onnx` (416×416, ~89 FPS CPU) — Max Speed
  - `yolox_tiny.onnx` (416×416, ~44 FPS CPU) — Balanced (Recommended)
  - `yolox_s.onnx` (640×640, ~12 FPS CPU) — High Accuracy
- **Fine-Tune / Export Modern Detectors on Free GPU**: Open `notebooks/train_custom_detector_colab.ipynb` in Google Colab (T4 GPU) to export **YOLO11s / YOLOv8s** or fine-tune on **VisDrone / CrowdHuman / custom datasets** to `.onnx`, then load it directly in the GUI via `Technical Settings & Custom Model -> Load Custom .onnx...` (`ONNXYOLOXDetector` auto-detects both YOLOX and YOLOv8/YOLO11 ONNX tensor formats).

### 4. Track Any Video via CLI
```powershell
# Using the installed console entrypoint (defaults to YOLOX-Tiny ONNX + calibrated HA-ByteTrack)
ha-bytetrack --input data/demo_videos/palace_crowd.mp4 --output results/tracked_palace.mp4 --save-mot results/tracked_palace.txt

# Track people + vehicles on the street demo
ha-bytetrack --input data/demo_videos/street_people_cars_bikes.mp4 --classes 0,1,2,3,5,7 --output results/tracked_street.mp4

# Switch trackers or toggle modules
python scripts/track_video.py --input data/demo_videos/palace_crowd.mp4 --output results/tracked_bt.mp4 --tracker bytetrack
```

Available `--tracker` options: `ha_bytetrack`, `bytetrack`, `ocsort`, `botsort_lite`, `sort`.  
Module toggle flags for experimentation: `--no-nsa`, `--no-oadt`, `--no-ocm`, `--no-oru`, `--no-ocr`, `--no-diou`, `--no-cmc`.

### 5. Python Library API
```python
import cv2
from ha_bytetrack import HAByteTrack, HAByteTrackConfig
from ha_bytetrack.detector import ONNXYOLOXDetector

detector = ONNXYOLOXDetector("data/real_demo/yolox_tiny.onnx", score_thresh=0.10)
tracker = HAByteTrack(HAByteTrackConfig.load_calibrated())

cap = cv2.VideoCapture("data/demo_videos/palace_crowd.mp4")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    dets = detector.detect(frame, return_classes=True) # (N, 6): [x1, y1, x2, y2, score, class_id]
    tracks = tracker.update(dets, frame=frame)         # list[STrack] with .track_id, .tlbr, .score, .class_id
```

### 6. Run Tests, Calibration, Benchmarks & Ablations
```powershell
# Run all unit, metric, calibration, demo video, and GUI tests
pytest -v

# Re-run all-around tracker calibration -> data/learned_tracker_config.json
python scripts/tune_tracker.py

# Run 30-sequence multi-regime MOT benchmark (SORT, ByteTrack, OC-SORT, BoT-SORT-Lite, HA-ByteTrack)
python scripts/run_benchmarks.py

# Run incremental & leave-one-out ablations + hyperparameter sweeps
python scripts/run_ablations.py

# Run side-by-side PETS2009 + YOLOX ONNX comparison (native & shake/dim-light)
python scripts/run_real_video_demo.py

# Regenerate benchmark and diagnostic charts under results/plots/
python scripts/plot_results.py
```

---

## Verified Benchmark Results

### Multi-Regime MOT Stress-Test Suite (6 Regimes × 5 Seeds = 30 Sequences, 9,000 Frames/Tracker)

| Tracker | HOTA (%) | DetA (%) | AssA (%) | MOTA (%) | IDF1 (%) | IDSW (30 seq) | CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SORT | 62.48 | 74.56 | 53.04 | 78.45 | 66.99 | 987 | **536.7** |
| OC-SORT | 65.85 | 74.72 | 58.47 | 78.76 | 72.48 | 746 | 349.8 |
| ByteTrack | 68.51 | 79.13 | 59.89 | 84.04 | 73.81 | 755 | 421.6 |
| BoT-SORT-Lite | 69.58 | 79.66 | 61.32 | 84.37 | 74.67 | 702 | 224.8 |
| **HA-ByteTrack** | **74.23** | **81.63** | **67.93** | **87.18** | **81.21** | **515** | 178.4 |

### Real-World PETS2009 (`vtest.avi` + Pretrained `YOLOX-Nano` ONNX on CPU)

| Condition | Tracker | Unique IDs | Mean Track Lifespan | Internal Gaps | Tracker FPS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Native PETS2009** | ByteTrack | 18 | 90.5 frames | **11** | 362.7 |
| | OC-SORT | 16 | 107.6 frames | 34 | 332.8 |
| | **HA-ByteTrack** | **14** | **118.5 frames (+30.9%)** | 14 | 58.9 |
| **Perturbed Shake + Dim** | ByteTrack | 21 | 73.7 frames | 40 | 351.7 |
| | OC-SORT | 32 | 48.2 frames | 60 | 339.1 |
| | **HA-ByteTrack** | **15** | **106.2 frames (+44.1%)** | **16** | 60.2 |

---

## Project Layout

```text
Master/
├── src/ha_bytetrack/
│   ├── __init__.py
│   ├── kalman.py                      # Standard KF, NSA-KF, and ORU virtual replay
│   ├── matching.py                    # IoU, GIoU, Scale-Modulated DIoU, OCM cost, Hungarian
│   ├── cmc.py                         # Masked Sparse Optical Flow Camera Motion Compensation
│   ├── track.py                       # STrack state machine, smoothing, & observation history
│   ├── ha_bytetrack.py                # HA-ByteTrack tracker + calibrated config loader & presets
│   ├── baselines.py                   # SORT, ByteTrack, OC-SORT, and BoT-SORT-Lite
│   ├── detector.py                    # Auto-format YOLOX / YOLOv8 / YOLO11 ONNX detector + HOG
│   ├── mot_io.py                      # MOTChallenge I/O and video bounding-box/trail overlay
│   ├── cli.py                         # `ha-bytetrack` command-line video tracker
│   └── gui.py                         # `ha-bytetrack-gui` eye-friendly Native Windows Studio
├── eval/
│   ├── metrics.py                     # Exact 19-threshold HOTA, DetA, AssA, MOTA, IDF1, IDSW, Frag
│   └── benchmark_suite.py             # 6-regime MOTChallenge stress-test sequence generator
├── scripts/
│   ├── run_gui.py                     # Desktop GUI launcher (also `run_gui.bat` in root)
│   ├── track_video.py                 # CLI launcher for tracking any video or webcam
│   ├── tune_tracker.py                # All-around 6-regime parameter calibration script
│   ├── create_training_notebook.py    # Generates GPU custom detector training/export notebook
│   ├── run_benchmarks.py              # 30-sequence multi-regime benchmark runner
│   ├── run_ablations.py               # Incremental/leave-one-out ablation & sensitivity sweeps
│   ├── run_real_video_demo.py         # Side-by-side PETS2009 + YOLOX ONNX comparison
│   ├── plot_results.py                # Generates diagnostic & benchmark charts in results/plots/
│   └── create_colab_notebook.py       # Generates Colab GPU evaluation notebook
├── notebooks/
│   ├── train_custom_detector_colab.ipynb # Free Colab T4 GPU fine-tuning & ONNX export (YOLO11/v8)
│   └── mot17_dancetrack_colab.ipynb      # Google Colab GPU evaluation on MOT17 / MOT20 / DanceTrack
├── tests/                             # Unit, metric, calibration, demo-video, & GUI tests (`pytest`)
├── run_gui.bat                        # One-click Windows batch launcher for the Desktop GUI
├── data/
│   ├── demo_videos/                   # 6 real open-source CV benchmark demo videos
│   ├── real_demo/                     # Bundled YOLOX-Nano, YOLOX-Tiny, YOLOX-S ONNX weights
│   └── learned_tracker_config.json    # Calibrated all-around HA-ByteTrack parameters
└── results/                           # JSON/CSV metrics, plots/, snapshots/, and tracked videos
```
