# HA-ByteTrack: Hybrid Adaptive Multi-Object Tracking

HA-ByteTrack is a real-time, appearance-free Multi-Object Tracking (MOT) system built on top of [ByteTrack](https://github.com/FoundationVision/ByteTrack). It extends the two-stage detection association framework with four modular components targeting occlusion handling, non-linear motion, moving cameras, and illumination or confidence shifts. The repository includes a Windows desktop application, a command-line interface, bundled ONNX detectors, open-source test videos, and reproducible evaluation scripts.

![HA-ByteTrack Desktop Interface](docs/gui_preview.png)

## Method Overview

1. **Noise-Scale Adaptive Kalman Filter (`NSA-KF`)** (`src/ha_bytetrack/kalman.py`):
   Modulates measurement noise covariance nonlinearly according to detection confidence ($\tilde{\mathbf{R}}_k = (\beta_{\min} + \alpha(1 - c_k)^\gamma)\mathbf{R}_k$). Low-confidence detections recovered in Stage 2 maintain track continuity without destabilizing velocity estimates.

2. **Occlusion-Aware Dynamic Thresholding (`OADT`)** (`src/ha_bytetrack/ha_bytetrack.py`):
   Adjusts the high-confidence threshold $\tau_{\text{high}}$ using scene-level exponential moving average confidence tracking and local overlap density ($\rho_j$), combined with occlusion-suppressed track initiation and nested sub-part containment filtering.

3. **Observation-Centric Momentum, Recovery, and Re-Update (`OCM / OCR / ORU`)** (`src/ha_bytetrack/matching.py`, `src/ha_bytetrack/track.py`):
   Adds observation-derived motion direction consistency to Stage-1 association (`OCM`), performs Stage-3 last-observation recovery (`OCR`) for drifted tracks, and replays interpolated virtual observations (`ORU`) upon re-activation.

4. **Scale-Modulated Distance-IoU (`DIoU`) and Sparse Optical Flow CMC** (`src/ha_bytetrack/matching.py`, `src/ha_bytetrack/cmc.py`):
   Retains geometric proximity information when bounding boxes have zero overlap, and compensates for camera motion by warping Kalman states and observation buffers via masked Lucas-Kanade optical flow and RANSAC affine estimation with automatic static-camera gating.

## Installation

Python 3.9 or higher is required. On Windows (PowerShell):

```powershell
git clone https://github.com/AhmedAbeed/HA-ByteTrack.git
cd HA-ByteTrack
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

## Usage

### 1. Desktop Application (Windows GUI)

After installing the environment, launch the desktop interface using any of the following methods:

```powershell
# Double-click Start_App.bat in Windows Explorer, or run:
.\Start_App.bat

# Via the installed console entrypoint (with .venv activated)
ha-bytetrack-gui

# Direct script execution
python scripts/run_gui.py
```

Desktop interface capabilities:
- Input selection from six bundled benchmark videos, local video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`), or live webcam input.
- Live target class filtering (`People`, `People + Vehicles`, `Vehicles Only`, `All Objects (80 Classes)`).
- Three detector speed/accuracy profiles (`Balanced`, `High Accuracy`, `Max Speed`) and support for custom `.onnx` detectors (YOLOX, YOLOv8, YOLO11).
- Side-by-side visual comparison (`ByteTrack` vs `HA-ByteTrack`), motion trail visualization, interactive timeline scrubbing, `.mp4` output export, and PNG snapshots saved under `results/snapshots/`.
- Expandable technical panel for switching baseline trackers (`HA-ByteTrack`, `ByteTrack`, `OC-SORT`, `BoT-SORT-Lite`, `SORT`), scene presets, confidence threshold, and live ablation toggles (`NSA-KF`, `OADT`, `OCM+ORU`, `CMC`).

### 2. Command-Line Interface

```powershell
# Track a video with default calibrated HA-ByteTrack and YOLOX-Tiny ONNX
ha-bytetrack --input data/demo_videos/palace_crowd.mp4 --output results/tracked_palace.mp4 --save-mot results/tracked_palace.txt

# Track people and vehicles on street footage
ha-bytetrack --input data/demo_videos/street_people_cars_bikes.mp4 --classes 0,1,2,3,5,7 --output results/tracked_street.mp4

# Run a baseline tracker or disable specific modules
python scripts/track_video.py --input data/demo_videos/palace_crowd.mp4 --output results/tracked_bt.mp4 --tracker bytetrack
```

Supported `--tracker` values: `ha_bytetrack`, `bytetrack`, `ocsort`, `botsort_lite`, `sort`.
Ablation flags: `--no-nsa`, `--no-oadt`, `--no-ocm`, `--no-oru`, `--no-ocr`, `--no-diou`, `--no-cmc`.

### 3. Python API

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
    dets = detector.detect(frame, return_classes=True)  # (N, 6): [x1, y1, x2, y2, score, class_id]
    tracks = tracker.update(dets, frame=frame)          # list[STrack]
cap.release()
```

## Included Demo Videos and Pretrained Detectors

### Demo Videos (`data/demo_videos/`)

| Sequence | File | Resolution and Length | Source |
| :--- | :--- | :---: | :--- |
| Palace Crowd | `data/demo_videos/palace_crowd.mp4` | 1280x720, 329 frames @ 30 FPS | [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack) |
| Street: People, Bikes and Cars | `data/demo_videos/street_people_cars_bikes.mp4` | 768x432, 647 frames @ 12 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| Indoor People Walking | `data/demo_videos/indoor_people_walking.mp4` | 768x432, 596 frames @ 12 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| Highway and Parking Cars | `data/demo_videos/traffic_cars.mp4` | 768x432, 377 frames @ 12.5 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| Retail Store Shoppers | `data/demo_videos/retail_store_shoppers.mp4` | 720x404, 3921 frames @ 59.9 FPS | [Intel OpenVINO Sample Videos](https://github.com/intel-iot-devkit/sample-videos) |
| PETS2009 Courtyard | `data/demo_videos/pets2009_courtyard.avi` | 768x576, 795 frames @ 10 FPS | [OpenCV / PETS2009](https://github.com/opencv/opencv_extra) |

### Bundled ONNX Detectors (`data/real_demo/`)

- `yolox_nano.onnx`: 416x416 input, ~89 FPS on CPU (Max Speed profile).
- `yolox_tiny.onnx`: 416x416 input, ~44 FPS on CPU (Balanced profile).
- `yolox_s.onnx`: 640x640 input, ~12 FPS on CPU (High Accuracy profile).

Custom YOLO11/YOLOv8 detectors can be fine-tuned and exported to `.onnx` using `notebooks/train_custom_detector_colab.ipynb` and loaded directly through the GUI or CLI.

## Tests and Reproducibility

```powershell
# Run unit, metric, calibration, demo video, and GUI tests
pytest -v

# Re-run multi-regime parameter calibration (outputs data/learned_tracker_config.json)
python scripts/tune_tracker.py

# Run 30-sequence multi-regime MOT benchmark
python scripts/run_benchmarks.py

# Run incremental and leave-one-out ablation studies
python scripts/run_ablations.py

# Run PETS2009 + YOLOX ONNX comparison (native and perturbed shake/dim-light)
python scripts/run_real_video_demo.py

# Regenerate evaluation plots under results/plots/
python scripts/plot_results.py
```

## Benchmark Results

### Multi-Regime MOT Stress-Test Suite (6 Regimes x 5 Seeds = 30 Sequences, 9,000 Frames per Tracker)

| Tracker | HOTA (%) | DetA (%) | AssA (%) | MOTA (%) | IDF1 (%) | IDSW (30 seq) | CPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SORT | 62.48 | 74.56 | 53.04 | 78.45 | 66.99 | 987 | 536.7 |
| OC-SORT | 65.85 | 74.72 | 58.47 | 78.76 | 72.48 | 746 | 349.8 |
| ByteTrack | 68.51 | 79.13 | 59.89 | 84.04 | 73.81 | 755 | 421.6 |
| BoT-SORT-Lite | 69.58 | 79.66 | 61.32 | 84.37 | 74.67 | 702 | 224.8 |
| **HA-ByteTrack** | **74.23** | **81.63** | **67.93** | **87.18** | **81.21** | **515** | 178.4 |

### Real-World PETS2009 (`vtest.avi` with Pretrained `YOLOX-Nano` ONNX on CPU)

| Condition | Tracker | Unique IDs | Mean Track Lifespan | Internal Gaps | Tracker FPS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Native PETS2009 | ByteTrack | 18 | 90.5 frames | 11 | 362.7 |
| | OC-SORT | 16 | 107.6 frames | 34 | 332.8 |
| | **HA-ByteTrack** | **14** | **118.5 frames (+30.9%)** | 14 | 58.9 |
| Perturbed Shake + Dim | ByteTrack | 21 | 73.7 frames | 40 | 351.7 |
| | OC-SORT | 32 | 48.2 frames | 60 | 339.1 |
| | **HA-ByteTrack** | **15** | **106.2 frames (+44.1%)** | **16** | 60.2 |

## Project Structure

```text
HA-ByteTrack/
├── src/ha_bytetrack/
│   ├── __init__.py
│   ├── kalman.py                      # Standard KF, NSA-KF, and ORU virtual replay
│   ├── matching.py                    # IoU, GIoU, Scale-Modulated DIoU, OCM cost, Hungarian matching
│   ├── cmc.py                         # Masked Sparse Optical Flow Camera Motion Compensation
│   ├── track.py                       # STrack state machine, box smoothing, observation history
│   ├── ha_bytetrack.py                # HA-ByteTrack core tracker, config loader, and scene presets
│   ├── baselines.py                   # SORT, ByteTrack, OC-SORT, and BoT-SORT-Lite implementations
│   ├── detector.py                    # Auto-format YOLOX / YOLOv8 / YOLO11 ONNX detector and HOG
│   ├── mot_io.py                      # MOTChallenge I/O and frame visualization utilities
│   ├── cli.py                         # Command-line video tracking entrypoint
│   └── gui.py                         # Native Windows Tkinter desktop GUI
├── eval/
│   ├── metrics.py                     # 19-threshold HOTA, DetA, AssA, MOTA, IDF1, IDSW, Frag
│   └── benchmark_suite.py             # 6-regime MOT stress-test sequence generator
├── scripts/
│   ├── run_gui.py                     # Desktop GUI launcher
│   ├── track_video.py                 # CLI video/webcam tracker
│   ├── tune_tracker.py                # Multi-regime parameter calibration
│   ├── run_benchmarks.py              # 30-sequence benchmark runner
│   ├── run_ablations.py               # Ablation and hyperparameter sensitivity runner
│   ├── run_real_video_demo.py         # PETS2009 + YOLOX ONNX comparison runner
│   └── plot_results.py                # Evaluation chart generator
├── notebooks/
│   ├── train_custom_detector_colab.ipynb
│   └── mot17_dancetrack_colab.ipynb
├── docs/
│   └── gui_preview.png                # Captured screenshot of the running desktop GUI
├── tests/                             # Automated unit, metric, video, and GUI tests
├── data/
│   ├── demo_videos/                   # 6 real open-source CV benchmark videos
│   ├── real_demo/                     # Pretrained YOLOX ONNX weights
│   └── learned_tracker_config.json    # Calibrated HA-ByteTrack parameters
├── results/                           # Benchmark tables, JSON logs, and plots
├── Start_App.bat                      # One-click Windows launcher using .venv
├── run_gui.bat                        # Standard Python GUI launcher
├── pyproject.toml
└── requirements.txt
```
