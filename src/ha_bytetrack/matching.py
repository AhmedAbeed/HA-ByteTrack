"""Geometric similarity, Observation-Centric Momentum, and Linear Assignment.

Implements vectorized IoU, GIoU, Distance-IoU (DIoU), Height-Modulated IoU,
Observation-Centric Momentum (OCM) angular direction cost, and exact Hungarian
matching via scipy.optimize.linear_sum_assignment.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes."""
    a = np.asarray(bboxes_a, dtype=np.float64)
    b = np.asarray(bboxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-9, inter / np.maximum(union, 1e-9), 0.0)


def giou_batch(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Generalized IoU (GIoU) in [-1, 1]."""
    a = np.asarray(bboxes_a, dtype=np.float64)
    b = np.asarray(bboxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    iou = inter / union

    ex1 = np.minimum(a[:, None, 0], b[None, :, 0])
    ey1 = np.minimum(a[:, None, 1], b[None, :, 1])
    ex2 = np.maximum(a[:, None, 2], b[None, :, 2])
    ey2 = np.maximum(a[:, None, 3], b[None, :, 3])
    enc_area = np.maximum((ex2 - ex1) * (ey2 - ey1), 1e-9)

    return iou - (enc_area - union) / enc_area


def diou_batch(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise Distance-IoU (DIoU), standard IoU, and center-distance penalty.

    DIoU(a, b) = IoU(a, b) - rho^2(center_a, center_b) / c^2
    where c is the diagonal length of the smallest enclosing box.

    Returns:
        (diou, iou, center_penalty) each of shape (len(a), len(b)).
    """
    a = np.asarray(bboxes_a, dtype=np.float64)
    b = np.asarray(bboxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        empty = np.zeros((len(a), len(b)), dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    iou = iou_batch(a, b)

    cx_a = 0.5 * (a[:, 0] + a[:, 2])
    cy_a = 0.5 * (a[:, 1] + a[:, 3])
    cx_b = 0.5 * (b[:, 0] + b[:, 2])
    cy_b = 0.5 * (b[:, 1] + b[:, 3])

    rho2 = (cx_a[:, None] - cx_b[None, :]) ** 2 + (cy_a[:, None] - cy_b[None, :]) ** 2

    ex1 = np.minimum(a[:, None, 0], b[None, :, 0])
    ey1 = np.minimum(a[:, None, 1], b[None, :, 1])
    ex2 = np.maximum(a[:, None, 2], b[None, :, 2])
    ey2 = np.maximum(a[:, None, 3], b[None, :, 3])
    c2 = np.maximum((ex2 - ex1) ** 2 + (ey2 - ey1) ** 2, 1e-9)

    penalty = np.clip(rho2 / c2, 0.0, 1.0)
    diou = iou - penalty
    return diou, iou, penalty


def iou_cost_matrix(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Standard ByteTrack IoU distance cost: 1 - IoU in [0, 1]."""
    return 1.0 - iou_batch(bboxes_a, bboxes_b)


def diou_cost_matrix(
    bboxes_a: np.ndarray,
    bboxes_b: np.ndarray,
    dist_weight: float = 0.2,
    scale_weight: float = 0.05,
) -> np.ndarray:
    """Smooth geometric cost combining IoU, center-distance penalty, and height consistency.

    C_geo(a, b) = (1 - IoU) + w_d * (rho^2 / c^2) + w_s * |h_a - h_b| / max(h_a, h_b)

    Even when IoU = 0 (fast non-linear motion or frame jump), the center-distance
    and scale terms preserve a clean spatial gradient for the linear assignment solver.
    """
    a = np.asarray(bboxes_a, dtype=np.float64)
    b = np.asarray(bboxes_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    _, iou, penalty = diou_batch(a, b)
    cost = (1.0 - iou) + dist_weight * penalty

    if scale_weight > 0.0:
        ha = np.maximum(a[:, 3] - a[:, 1], 1.0)
        hb = np.maximum(b[:, 3] - b[:, 1], 1.0)
        scale_diff = np.abs(ha[:, None] - hb[None, :]) / np.maximum(
            np.maximum(ha[:, None], hb[None, :]), 1.0
        )
        cost = cost + scale_weight * scale_diff

    return cost


def speed_direction_batch(
    boxes_from: np.ndarray, boxes_to: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized displacement direction (dy, dx) and magnitude between boxes."""
    cx1 = 0.5 * (boxes_from[:, 0] + boxes_from[:, 2])
    cy1 = 0.5 * (boxes_from[:, 1] + boxes_from[:, 3])
    cx2 = 0.5 * (boxes_to[:, 0] + boxes_to[:, 2])
    cy2 = 0.5 * (boxes_to[:, 1] + boxes_to[:, 3])

    dx = cx2[None, :] - cx1[:, None]
    dy = cy2[None, :] - cy1[:, None]
    norm = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-6)
    return dy / norm, dx / norm, norm


def ocm_angle_cost(
    track_velocities: np.ndarray,
    track_valid_vel: np.ndarray,
    track_prev_boxes: np.ndarray,
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    weight: float = 0.2,
) -> np.ndarray:
    """Observation-Centric Momentum (OCM) angular direction cost matrix.

    Measures angular discrepancy delta_theta / pi in [0, 1] between a track's
    historical observation-based velocity direction and the candidate displacement
    from a historical observation to each candidate detection.

    Args:
        track_velocities: (M, 2) unit vectors (vy, vx) from past observations.
        track_valid_vel: (M,) bool mask indicating tracks with reliable velocity.
        track_prev_boxes: (M, 4) tlbr reference observation boxes for each track.
        det_boxes: (N, 4) candidate detection boxes in tlbr format.
        det_scores: (N,) candidate detection confidence scores.
        weight: Scaling factor lambda_v for the angular cost term.

    Returns:
        Cost matrix of shape (M, N) with non-negative angular penalties.
    """
    m = len(track_prev_boxes)
    n = len(det_boxes)
    if m == 0 or n == 0 or weight <= 0.0:
        return np.zeros((m, n), dtype=np.float64)

    cand_dy, cand_dx, cand_norm = speed_direction_batch(track_prev_boxes, det_boxes)
    vy = track_velocities[:, 0:1]
    vx = track_velocities[:, 1:2]

    cos_sim = np.clip(vy * cand_dy + vx * cand_dx, -1.0, 1.0)
    angle_diff = np.arccos(cos_sim) / np.pi  # in [0, 1]

    # Only apply angular penalty where track has real motion and displacement is non-trivial
    valid_mask = track_valid_vel[:, None] & (cand_norm > 2.0)
    score_factor = np.clip(det_scores, 0.1, 1.0)[None, :]
    cost = np.where(valid_mask, weight * score_factor * angle_diff, 0.0)
    return cost


def fuse_score(cost_matrix: np.ndarray, det_scores: np.ndarray) -> np.ndarray:
    """ByteTrack score-fused IoU cost: 1 - (1 - C) * s_j."""
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = np.clip(1.0 - cost_matrix, 0.0, 1.0)
    fused_sim = iou_sim * np.asarray(det_scores, dtype=np.float64)[None, :]
    return 1.0 - fused_sim


def linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve minimum-cost bipartite matching subject to cost <= thresh.

    Returns:
        (matches, unmatched_a, unmatched_b) where:
          - matches: (K, 2) int array of (row_idx, col_idx)
          - unmatched_a: (M - K,) int array
          - unmatched_b: (N - K,) int array
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0], dtype=int),
            np.arange(cost_matrix.shape[1], dtype=int),
        )

    # Guard against inf/nan for scipy's linear_sum_assignment
    safe_cost = np.where(np.isfinite(cost_matrix), cost_matrix, 1e5)
    row_ind, col_ind = linear_sum_assignment(safe_cost)

    matches: List[Tuple[int, int]] = []
    matched_a = set()
    matched_b = set()
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= thresh:
            matches.append((int(r), int(c)))
            matched_a.add(int(r))
            matched_b.add(int(c))

    unmatched_a = np.array(
        [i for i in range(cost_matrix.shape[0]) if i not in matched_a], dtype=int
    )
    unmatched_b = np.array(
        [j for j in range(cost_matrix.shape[1]) if j not in matched_b], dtype=int
    )
    matches_arr = (
        np.array(matches, dtype=int) if matches else np.empty((0, 2), dtype=int)
    )
    return matches_arr, unmatched_a, unmatched_b
