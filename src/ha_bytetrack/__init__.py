"""HA-ByteTrack: Hybrid Adaptive ByteTrack for Multi-Object Tracking.

Extends ByteTrack (Zhang et al., ECCV 2022) with:
  1. Noise-Scale Adaptive Kalman Filter (NSA-KF)
  2. Occlusion-Aware Dynamic Thresholding (OADT)
  3. Observation-Centric Momentum, Recovery, and Re-Update (OCM / OCR / ORU)
  4. Distance-IoU (DIoU) geometric cost & Sparse Optical Flow CMC
"""

from .kalman import KalmanFilter, NSAKalmanFilter, apply_oru
from .ha_bytetrack import HAByteTrack, HAByteTrackConfig, PRESET_CONFIGS
from .baselines import SORTTracker, ByteTrackTracker, OCSORTTracker, BoTSORTLiteTracker
from .detector import COCO_CLASSES
from .track import STrack, TrackState

__all__ = [
    "KalmanFilter",
    "NSAKalmanFilter",
    "apply_oru",
    "HAByteTrack",
    "HAByteTrackConfig",
    "PRESET_CONFIGS",
    "COCO_CLASSES",
    "SORTTracker",
    "ByteTrackTracker",
    "OCSORTTracker",
    "BoTSORTLiteTracker",
    "STrack",
    "TrackState",
]

__version__ = "1.0.0"
