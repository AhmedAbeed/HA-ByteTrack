"""Kalman Filter implementations for Multi-Object Tracking.

Includes:
  - KalmanFilter: Standard 8-state constant-velocity filter matching
    FoundationVision/ByteTrack (Zhang et al., ECCV 2022).
  - NSAKalmanFilter: Noise-Scale Adaptive Kalman Filter modulating measurement
    noise covariance inversely with detection confidence.
  - apply_oru: Observation-Centric Re-Update (ORU) for mitigating Kalman drift
    after multi-frame occlusions via virtual linear observation replay.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


class KalmanFilter:
    """Standard 8-state linear constant-velocity Kalman Filter in image space.

    State vector:
        x = [cx, cy, a, h, vx, vy, va, vh]^T
    where (cx, cy) is bounding box center, a = w / h is aspect ratio,
    h is height, and (vx, vy, va, vh) are their respective velocities.
    """

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create track state from an unassociated measurement [cx, cy, a, h]."""
        mean_pos = np.asarray(measurement, dtype=np.float64)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = max(float(measurement[3]), 1.0)
        std = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run one Kalman filter prediction step."""
        h = max(float(mean[3]), 1.0)
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        next_mean = self._motion_mat @ mean
        next_cov = (
            self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        )
        return next_mean, next_cov

    def multi_predict(
        self, means: np.ndarray, covariances: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized Kalman prediction for N tracks simultaneously."""
        n = len(means)
        if n == 0:
            return means, covariances

        hs = np.maximum(means[:, 3], 1.0)
        std_pos = [
            self._std_weight_position * hs,
            self._std_weight_position * hs,
            1e-2 * np.ones_like(hs),
            self._std_weight_position * hs,
        ]
        std_vel = [
            self._std_weight_velocity * hs,
            self._std_weight_velocity * hs,
            1e-5 * np.ones_like(hs),
            self._std_weight_velocity * hs,
        ]
        sqr = np.square(np.r_[std_pos, std_vel]).T  # (N, 8)

        motion_cov = np.zeros((n, 8, 8), dtype=np.float64)
        idx = np.arange(8)
        motion_cov[:, idx, idx] = sqr

        next_means = means @ self._motion_mat.T
        next_covs = (
            np.einsum("ij,njk,lk->nil", self._motion_mat, covariances, self._motion_mat)
            + motion_cov
        )
        return next_means, next_covs

    def _measurement_cov(
        self, mean: np.ndarray, confidence: float | None = None
    ) -> np.ndarray:
        """Compute base measurement noise covariance matrix R_k."""
        h = max(float(mean[3]), 1.0)
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        return np.diag(np.square(std))

    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        confidence: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Project state distribution to measurement space."""
        innovation_cov = self._measurement_cov(mean, confidence=confidence)
        proj_mean = self._update_mat @ mean
        proj_cov = (
            self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        )
        return proj_mean, proj_cov

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
        confidence: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter measurement correction step."""
        projected_mean, projected_cov = self.project(
            mean, covariance, confidence=confidence
        )
        kalman_gain = np.linalg.solve(
            projected_cov,
            (covariance @ self._update_mat.T).T,
        ).T
        innovation = np.asarray(measurement, dtype=np.float64) - projected_mean

        new_mean = mean + innovation @ kalman_gain.T
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        # Enforce numerical symmetry
        new_cov = 0.5 * (new_cov + new_cov.T)
        return new_mean, new_cov


class NSAKalmanFilter(KalmanFilter):
    """Noise-Scale Adaptive Kalman Filter (NSA-KF).

    Modulates measurement noise covariance using detection confidence c_k in [0, 1]:

        R_tilde_k = (beta_min + alpha * (1 - c_k)^gamma) * R_k

    When detection confidence is high (e.g., c_k = 0.95), measurement trust is
    strong (scale ~ beta_min). When rescuing low-confidence occluded boxes during
    ByteTrack's Stage-2 association (e.g., c_k = 0.20), R_tilde_k increases
    substantially so noisy box jitter does not corrupt the track velocity estimate.
    """

    def __init__(
        self,
        beta_min: float = 0.25,
        alpha: float = 3.0,
        gamma: float = 1.5,
    ) -> None:
        super().__init__()
        self.beta_min = float(beta_min)
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def noise_scale(self, confidence: float | None) -> float:
        """Return strictly positive noise scaling factor for a confidence score."""
        if confidence is None:
            return 1.0
        c = float(np.clip(confidence, 0.0, 1.0))
        return self.beta_min + self.alpha * ((1.0 - c) ** self.gamma)

    def _measurement_cov(
        self, mean: np.ndarray, confidence: float | None = None
    ) -> np.ndarray:
        base_r = super()._measurement_cov(mean, confidence=None)
        scale = self.noise_scale(confidence)
        return scale * base_r


def apply_oru(
    kf: KalmanFilter,
    saved_mean: np.ndarray,
    saved_cov: np.ndarray,
    last_obs_xyah: np.ndarray,
    new_obs_xyah: np.ndarray,
    frame_gap: int,
    new_confidence: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Observation-Centric Re-Update (ORU) for post-occlusion state recovery.

    Generates linearly interpolated virtual trajectory observations across the
    occlusion gap [t_1, t_2] and replays Kalman predict/update steps from the
    pre-occlusion state snapshot (saved_mean, saved_cov), eliminating linear
    Kalman drift accumulated during unobserved frames.

    Args:
        kf: KalmanFilter or NSAKalmanFilter instance.
        saved_mean: State mean at last observed frame t_1.
        saved_cov: State covariance at last observed frame t_1.
        last_obs_xyah: Observation [cx, cy, a, h] at t_1.
        new_obs_xyah: Re-associated observation [cx, cy, a, h] at t_2.
        frame_gap: Number of frames elapsed (t_2 - t_1). Must be >= 1.
        new_confidence: Detection confidence at t_2.

    Returns:
        (updated_mean, updated_cov) at frame t_2.
    """
    mean = saved_mean.copy()
    cov = saved_cov.copy()
    gap = max(int(frame_gap), 1)

    if gap == 1:
        mean, cov = kf.predict(mean, cov)
        return kf.update(mean, cov, new_obs_xyah, confidence=new_confidence)

    # Cap virtual replay steps for extreme gaps while preserving exact endpoint velocity
    steps = min(gap, 30)
    z_start = np.asarray(last_obs_xyah, dtype=np.float64)
    z_end = np.asarray(new_obs_xyah, dtype=np.float64)

    # Intermediate virtual observations use slightly reduced confidence
    virt_conf = 0.65 if new_confidence is None else min(float(new_confidence), 0.75)

    for step in range(1, steps + 1):
        ratio = step / float(steps)
        virtual_z = (1.0 - ratio) * z_start + ratio * z_end
        mean, cov = kf.predict(mean, cov)
        c = new_confidence if step == steps else virt_conf
        mean, cov = kf.update(mean, cov, virtual_z, confidence=c)

    return mean, cov
