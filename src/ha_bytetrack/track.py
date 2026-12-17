"""Track state representation and lifecycle management (STrack)."""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, List, Optional, Tuple
import numpy as np

from .kalman import KalmanFilter, apply_oru
from .cmc import warp_kalman_state, warp_tlbr, warp_tlbr_batch


class TrackState(IntEnum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class STrack:
    """Single-target track object supporting ByteTrack, NSA-KF, OCM, ORU, and CMC."""

    def __init__(
        self,
        tlwh: np.ndarray,
        score: float,
        track_id: int = 0,
        delta_t: int = 3,
        class_id: int = 0,
    ) -> None:
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.score = float(score)
        self.track_id = int(track_id)
        self.delta_t = int(delta_t)
        self.class_id = int(class_id)

        self.state = TrackState.New
        self.is_activated = False
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0
        self.nested_frames = 0
        self.time_since_update = 0

        self.kalman_filter: Optional[KalmanFilter] = None
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

        # Observation history for Observation-Centric Momentum (OCM) & Recovery (OCR)
        self.observations: Dict[int, np.ndarray] = {}
        self.last_obs_tlbr: np.ndarray = self.tlwh_to_tlbr(self._tlwh)
        self.last_obs_frame: int = 0
        self.velocity: Optional[np.ndarray] = None  # unit vector [vy, vx]

        # Pre-occlusion snapshot for Observation-Centric Re-Update (ORU)
        self.saved_mean: Optional[np.ndarray] = None
        self.saved_cov: Optional[np.ndarray] = None
        self.saved_obs_xyah: Optional[np.ndarray] = None
        self.saved_frame: int = 0

        # Exponentially smoothed box for jitter-free GUI rendering (does not alter self.tlbr)
        self.smooth_tlbr: Optional[np.ndarray] = self.last_obs_tlbr.copy()

    @staticmethod
    def tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
        """Convert [x, y, w, h] to [cx, cy, aspect_ratio, h]."""
        ret = np.asarray(tlwh, dtype=np.float64).copy()
        ret[0] += ret[2] / 2.0
        ret[1] += ret[3] / 2.0
        ret[2] /= max(ret[3], 1e-6)
        return ret

    @staticmethod
    def tlwh_to_tlbr(tlwh: np.ndarray) -> np.ndarray:
        """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
        ret = np.asarray(tlwh, dtype=np.float64).copy()
        ret[2] += ret[0]
        ret[3] += ret[1]
        return ret

    @staticmethod
    def tlbr_to_tlwh(tlbr: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [x, y, w, h]."""
        ret = np.asarray(tlbr, dtype=np.float64).copy()
        ret[2] -= ret[0]
        ret[3] -= ret[1]
        return ret

    @staticmethod
    def tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
        return STrack.tlwh_to_xyah(STrack.tlbr_to_tlwh(tlbr))

    @property
    def tlwh(self) -> np.ndarray:
        """Current bounding box in [x, y, w, h] format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[3] = max(ret[3], 1.0)
        ret[2] = max(ret[2] * ret[3], 1.0)
        ret[:2] -= ret[2:] / 2.0
        return ret

    @property
    def tlbr(self) -> np.ndarray:
        """Current bounding box in [x1, y1, x2, y2] format."""
        return self.tlwh_to_tlbr(self.tlwh)

    @property
    def end_frame(self) -> int:
        return self.frame_id

    def display_tlbr(self, smooth: bool = False) -> np.ndarray:
        """Return display bounding box (optionally smoothed for sleek UI rendering)."""
        if smooth and self.smooth_tlbr is not None:
            return self.smooth_tlbr
        return self.tlbr

    def _record_observation(self, frame_id: int, tlbr: np.ndarray) -> None:
        """Store confirmed observation and update observation-centric velocity."""
        tlbr = np.asarray(tlbr, dtype=np.float64).copy()
        # Compute velocity relative to an observation ~delta_t frames earlier
        prev_obs = self.k_previous_obs(frame_id, self.delta_t)
        if prev_obs is not None:
            cx1, cy1 = 0.5 * (prev_obs[0] + prev_obs[2]), 0.5 * (prev_obs[1] + prev_obs[3])
            cx2, cy2 = 0.5 * (tlbr[0] + tlbr[2]), 0.5 * (tlbr[1] + tlbr[3])
            dx, dy = cx2 - cx1, cy2 - cy1
            norm = float(np.hypot(dx, dy))
            if norm > 1.5:
                self.velocity = np.array([dy / norm, dx / norm], dtype=np.float64)

        self.observations[frame_id] = tlbr
        self.last_obs_tlbr = tlbr
        self.last_obs_frame = frame_id

        # Keep rolling history bounded for O(1) memory
        if len(self.observations) > 40:
            oldest_key = min(self.observations.keys())
            del self.observations[oldest_key]

    def k_previous_obs(self, cur_frame: int, delta_t: int) -> Optional[np.ndarray]:
        """Retrieve observation closest to (cur_frame - delta_t), falling back to latest."""
        if not self.observations:
            return None
        for dt in range(delta_t, 0, -1):
            key = cur_frame - dt
            if key in self.observations:
                return self.observations[key]
        max_key = max(self.observations.keys())
        if max_key < cur_frame:
            return self.observations[max_key]
        return None

    def _save_snapshot(self, frame_id: int, obs_xyah: np.ndarray) -> None:
        if self.mean is not None and self.covariance is not None:
            self.saved_mean = self.mean.copy()
            self.saved_cov = self.covariance.copy()
            self.saved_obs_xyah = obs_xyah.copy()
            self.saved_frame = frame_id

    def activate(
        self,
        kalman_filter: KalmanFilter,
        frame_id: int,
        track_id: int,
        force_active: bool = False,
    ) -> None:
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = int(track_id)
        xyah = self.tlwh_to_xyah(self._tlwh)
        self.mean, self.covariance = self.kalman_filter.initiate(xyah)

        self.tracklet_len = 0
        self.nested_frames = 0
        self.state = TrackState.Tracked
        self.is_activated = force_active or (frame_id == 1)
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.time_since_update = 0

        self._record_observation(frame_id, self.tlwh_to_tlbr(self._tlwh))
        self._save_snapshot(frame_id, xyah)
        self.smooth_tlbr = self.tlbr
        self.nested_frames = 0

    def update(
        self,
        new_tlwh: np.ndarray,
        score: float,
        frame_id: int,
        use_nsa: bool = True,
        use_oru: bool = False,
        class_id: Optional[int] = None,
    ) -> None:
        """Update track state with a matched detection."""
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        new_xyah = self.tlwh_to_xyah(new_tlwh)
        conf = float(score) if use_nsa else None

        was_lost = (self.state == TrackState.Lost) or (self.time_since_update > 1)
        if (
            use_oru
            and was_lost
            and self.saved_mean is not None
            and self.saved_cov is not None
            and self.saved_obs_xyah is not None
            and frame_id > self.saved_frame
        ):
            self.mean, self.covariance = apply_oru(
                self.kalman_filter,
                self.saved_mean,
                self.saved_cov,
                self.saved_obs_xyah,
                new_xyah,
                frame_gap=frame_id - self.saved_frame,
                new_confidence=conf,
            )
        else:
            self.mean, self.covariance = self.kalman_filter.update(
                self.mean, self.covariance, new_xyah, confidence=conf
            )

        self._tlwh = np.asarray(new_tlwh, dtype=np.float64).copy()
        self.score = float(score)
        if class_id is not None:
            self.class_id = int(class_id)
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.time_since_update = 0
        self.state = TrackState.Tracked
        self.is_activated = True

        self._record_observation(frame_id, self.tlwh_to_tlbr(new_tlwh))
        self._save_snapshot(frame_id, new_xyah)
        cur_tlbr = self.tlbr
        if was_lost or self.smooth_tlbr is None:
            self.smooth_tlbr = cur_tlbr
        else:
            self.smooth_tlbr = 0.80 * cur_tlbr + 0.20 * self.smooth_tlbr

    def re_activate(
        self,
        new_tlwh: np.ndarray,
        score: float,
        frame_id: int,
        use_nsa: bool = True,
        use_oru: bool = True,
        class_id: Optional[int] = None,
    ) -> None:
        """Re-activate a previously lost track with optional ORU replay."""
        self.update(
            new_tlwh=new_tlwh,
            score=score,
            frame_id=frame_id,
            use_nsa=use_nsa,
            use_oru=use_oru,
            class_id=class_id,
        )
        self.tracklet_len = 0
        self.nested_frames = 0

    def predict(self) -> None:
        """Predict next state for a single track."""
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0.0  # Damp height velocity when lost (ByteTrack convention)
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )
        self.time_since_update += 1

    @staticmethod
    def multi_predict(stracks: List["STrack"], kf: KalmanFilter) -> None:
        """Vectorized Kalman prediction for a list of tracks."""
        if not stracks:
            return
        means = np.asarray([t.mean.copy() for t in stracks], dtype=np.float64)
        covs = np.asarray([t.covariance for t in stracks], dtype=np.float64)
        for i, t in enumerate(stracks):
            if t.state != TrackState.Tracked:
                means[i, 7] = 0.0
        next_means, next_covs = kf.multi_predict(means, covs)
        for i, t in enumerate(stracks):
            t.mean = next_means[i]
            t.covariance = next_covs[i]
            t.time_since_update += 1

    def apply_cmc(self, H: np.ndarray) -> None:
        """Apply camera motion compensation warp H to state and observations."""
        if (
            abs(float(H[0, 2])) < 0.25
            and abs(float(H[1, 2])) < 0.25
            and abs(float(H[0, 0]) - 1.0) < 1.5e-3
            and abs(float(H[1, 1]) - 1.0) < 1.5e-3
            and abs(float(H[0, 1])) < 1.5e-3
            and abs(float(H[1, 0])) < 1.5e-3
        ):
            return
        if self.mean is not None and self.covariance is not None:
            self.mean, self.covariance = warp_kalman_state(self.mean, self.covariance, H)
        if self.saved_mean is not None and self.saved_cov is not None:
            self.saved_mean, self.saved_cov = warp_kalman_state(
                self.saved_mean, self.saved_cov, H
            )
            if self.saved_obs_xyah is not None:
                cx, cy, a, h = self.saved_obs_xyah
                w = a * h
                warped = warp_tlbr(
                    np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]), H
                )
                self.saved_obs_xyah = self.tlbr_to_xyah(warped)
        self.last_obs_tlbr = warp_tlbr(self.last_obs_tlbr, H)
        if self.smooth_tlbr is not None:
            self.smooth_tlbr = warp_tlbr(self.smooth_tlbr, H)
        if self.observations:
            keys = list(self.observations.keys())
            warped_all = warp_tlbr_batch(
                np.asarray([self.observations[k] for k in keys], dtype=np.float64), H
            )
            for idx, k in enumerate(keys):
                self.observations[k] = warped_all[idx]

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed
