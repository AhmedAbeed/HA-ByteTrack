"""Unit tests for IoU, DIoU, GIoU, OCM velocity direction cost, and Hungarian solver."""

from __future__ import annotations

import numpy as np
from ha_bytetrack.matching import (
    diou_batch,
    diou_cost_matrix,
    giou_batch,
    iou_batch,
    linear_assignment,
    ocm_angle_cost,
)


def test_iou_and_diou_properties() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])
    b = np.array([[0.0, 0.0, 10.0, 10.0], [12.0, 0.0, 22.0, 10.0], [100.0, 100.0, 110.0, 110.0]])

    iou = iou_batch(a, b)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 0.0)
    assert np.isclose(iou[0, 2], 0.0)

    diou, _, pen = diou_batch(a, b)
    # Identical box: DIoU == 1.0, penalty == 0.0
    assert np.isclose(diou[0, 0], 1.0)
    assert np.isclose(pen[0, 0], 0.0)

    # Disjoint boxes: IoU is 0 for both b[1] (close) and b[2] (far),
    # whereas DIoU cost strictly prefers closer box b[1] over far box b[2]
    cost = diou_cost_matrix(a, b, dist_weight=0.25, scale_weight=0.0)
    assert cost[0, 1] < cost[0, 2]

    giou = giou_batch(a, b)
    assert np.isclose(giou[0, 0], 1.0)
    assert giou[0, 1] > giou[0, 2]


def test_ocm_angle_cost_penalizes_wrong_direction() -> None:
    # Track moving strictly right: unit vector (vy=0, vx=1)
    vel = np.array([[0.0, 1.0]])
    valid = np.array([True])
    prev_box = np.array([[100.0, 100.0, 140.0, 200.0]])

    # Candidate 0 continues right; Candidate 1 jumps backwards left
    dets = np.array(
        [
            [120.0, 100.0, 160.0, 200.0],
            [80.0, 100.0, 120.0, 200.0],
        ]
    )
    scores = np.array([0.9, 0.9])
    cost = ocm_angle_cost(vel, valid, prev_box, dets, scores, weight=0.2)
    assert np.isclose(cost[0, 0], 0.0, atol=1e-5)
    assert np.isclose(cost[0, 1], 0.2 * 0.9 * 1.0, atol=1e-5)


def test_linear_assignment_thresholding() -> None:
    cost = np.array([[0.1, 0.9], [0.8, 0.2], [0.95, 0.92]])
    matches, u_a, u_b = linear_assignment(cost, thresh=0.5)
    assert matches.tolist() == [[0, 0], [1, 1]]
    assert u_a.tolist() == [2]
    assert u_b.tolist() == []
