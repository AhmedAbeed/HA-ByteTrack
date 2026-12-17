"""Fast Sparse Optical Flow Camera Motion Compensation (CMC).

Estimates frame-to-frame global 2D affine camera motion using background
Shi-Tomasi keypoints (masked outside foreground detections) and Lucas-Kanade
optical flow with RANSAC partial-affine fitting, following BoT-SORT's
sparseOptFlow paradigm with lightweight downscaling for real-time CPU execution.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class SparseOptFlowCMC:
    """Lightweight global affine camera motion estimator via sparse optical flow."""

    def __init__(
        self,
        downscale: float = 2.0,
        max_corners: int = 140,
        quality_level: float = 0.015,
        min_distance: int = 10,
        min_inliers: int = 8,
        target_width: int = 320,
        static_diff_thresh: float = 1.6,
        reuse_kpts_interval: int = 5,
    ) -> None:
        self.downscale = max(float(downscale), 1.0)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.min_inliers = int(min_inliers)
        self.target_width = int(target_width)
        self.static_diff_thresh = float(static_diff_thresh)
        self.reuse_kpts_interval = max(1, int(reuse_kpts_interval))

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_kpts: Optional[np.ndarray] = None
        self._frames_since_detect: int = 0

    def reset(self) -> None:
        """Clear previous frame cache."""
        self._prev_gray = None
        self._prev_kpts = None
        self._frames_since_detect = 0

    def apply(
        self,
        frame: Optional[np.ndarray],
        detections_tlbr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Estimate 2x3 affine warp matrix H mapping previous frame -> current frame.

        Includes a fast static-camera auto-gate (background MAE check) and
        RANSAC inlier keypoint reuse across consecutive frames.
        """
        identity = np.eye(2, 3, dtype=np.float64)
        if frame is None or cv2 is None:
            return identity

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        eff_scale = max(self.downscale, w / float(max(self.target_width, 64)))
        if eff_scale > 1.05:
            small_w = max(int(round(w / eff_scale)), 32)
            small_h = max(int(round(h / eff_scale)), 32)
            gray_small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
            scale_x = w / float(small_w)
            scale_y = h / float(small_h)
        else:
            gray_small = gray if frame.ndim == 3 else gray.copy()
            scale_x = scale_y = 1.0

        sh, sw = gray_small.shape[:2]
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        margin_x = max(int(0.02 * sw), 2)
        margin_y = max(int(0.02 * sh), 2)
        mask[:margin_y, :] = 0
        mask[-margin_y:, :] = 0
        mask[:, :margin_x] = 0
        mask[:, -margin_x:] = 0

        if detections_tlbr is not None and len(detections_tlbr) > 0:
            inv_sx = 1.0 / scale_x
            inv_sy = 1.0 / scale_y
            for box in detections_tlbr:
                x1 = max(0, int(box[0] * inv_sx) - 2)
                y1 = max(0, int(box[1] * inv_sy) - 2)
                x2 = min(sw, int(box[2] * inv_sx) + 2)
                y2 = min(sh, int(box[3] * inv_sy) + 2)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0

        # Static-camera auto-gate: skip optical flow + RANSAC when background is stationary
        if self._prev_gray is not None and self._prev_gray.shape == gray_small.shape:
            g_cur = gray_small[::4, ::4]
            g_prev = self._prev_gray[::4, ::4]
            m_sub = mask[::4, ::4] > 0
            if np.any(m_sub):
                bg_mae = float(
                    np.abs(g_cur[m_sub].astype(np.int16) - g_prev[m_sub].astype(np.int16)).mean()
                )
                if bg_mae < self.static_diff_thresh:
                    self._prev_gray = gray_small
                    self._frames_since_detect += 1
                    return identity

        if self._prev_gray is None or self._prev_kpts is None or len(self._prev_kpts) < self.min_inliers:
            kpts = cv2.goodFeaturesToTrack(
                gray_small,
                maxCorners=self.max_corners,
                qualityLevel=self.quality_level,
                minDistance=self.min_distance,
                mask=mask,
                blockSize=3,
            )
            self._prev_gray = gray_small
            self._prev_kpts = kpts
            self._frames_since_detect = 0
            return identity

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray_small,
            self._prev_kpts,
            None,
            winSize=(11, 11),
            maxLevel=1,
        )

        H = identity
        reusable_kpts: Optional[np.ndarray] = None
        if next_pts is not None and status is not None:
            good_mask = status.ravel() == 1
            src_pts = self._prev_kpts[good_mask].reshape(-1, 2)
            dst_pts = next_pts[good_mask].reshape(-1, 2)

            if len(src_pts) >= self.min_inliers:
                M, inliers = cv2.estimateAffinePartial2D(
                    src_pts,
                    dst_pts,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=2.0,
                )
                if M is not None and inliers is not None and int(inliers.sum()) >= self.min_inliers:
                    H = M.astype(np.float64)
                    H[0, 2] *= scale_x
                    H[1, 2] *= scale_y
                    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
                    if not (0.8 <= det <= 1.25) or abs(H[0, 2]) > w * 0.25 or abs(H[1, 2]) > h * 0.25:
                        H = identity
                    else:
                        inlier_mask = inliers.ravel().astype(bool)
                        kept = dst_pts[inlier_mask]
                        # Keep only points inside current valid background mask
                        ix = np.clip(np.round(kept[:, 0]).astype(int), 0, sw - 1)
                        iy = np.clip(np.round(kept[:, 1]).astype(int), 0, sh - 1)
                        valid_bg = mask[iy, ix] > 0
                        kept = kept[valid_bg]
                        if len(kept) >= 45:
                            reusable_kpts = kept.reshape(-1, 1, 2).astype(np.float32)

        self._prev_gray = gray_small
        self._frames_since_detect += 1
        if reusable_kpts is not None and self._frames_since_detect < self.reuse_kpts_interval:
            self._prev_kpts = reusable_kpts
        else:
            self._prev_kpts = cv2.goodFeaturesToTrack(
                gray_small,
                maxCorners=self.max_corners,
                qualityLevel=self.quality_level,
                minDistance=self.min_distance,
                mask=mask,
                blockSize=3,
            )
            self._frames_since_detect = 0
        return H


def warp_tlbr_batch(boxes: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Vectorized 2x3 affine warp for an (N, 4) array of [x1, y1, x2, y2] boxes."""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    ones = np.ones_like(x1)
    # Shape (N, 4, 3) corners
    corners = np.stack(
        [
            np.stack([x1, y1, ones], axis=1),
            np.stack([x2, y1, ones], axis=1),
            np.stack([x2, y2, ones], axis=1),
            np.stack([x1, y2, ones], axis=1),
        ],
        axis=1,
    )
    warped = corners @ H.T  # (N, 4, 2)
    return np.column_stack(
        [
            warped[:, :, 0].min(axis=1),
            warped[:, :, 1].min(axis=1),
            warped[:, :, 0].max(axis=1),
            warped[:, :, 1].max(axis=1),
        ]
    )


def warp_tlbr(tlbr: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix H to a bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = float(tlbr[0]), float(tlbr[1]), float(tlbr[2]), float(tlbr[3])
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float64,
    )
    warped = corners @ H.T
    return np.array(
        [
            warped[:, 0].min(),
            warped[:, 1].min(),
            warped[:, 0].max(),
            warped[:, 1].max(),
        ],
        dtype=np.float64,
    )


def warp_kalman_state(
    mean: np.ndarray, covariance: np.ndarray, H: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp Kalman state [cx, cy, a, h, vx, vy, va, vh] and covariance by affine H."""
    R = H[:2, :2]
    t = H[:2, 2]

    new_mean = mean.copy()
    new_mean[:2] = R @ mean[:2] + t
    new_mean[4:6] = R @ mean[4:6]

    # Scale height if uniform zoom is present
    scale = float(np.sqrt(max(abs(R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0]), 1e-6)))
    new_mean[3] = mean[3] * scale
    new_mean[7] = mean[7] * scale

    R8 = np.eye(8, dtype=np.float64)
    R8[:2, :2] = R
    R8[3, 3] = scale
    R8[4:6, 4:6] = R
    R8[7, 7] = scale

    new_cov = R8 @ covariance @ R8.T
    new_cov = 0.5 * (new_cov + new_cov.T)
    return new_mean, new_cov
