"""Analytical verification tests for HOTA, CLEAR MOT (MOTA/IDSW), and IDF1."""

from __future__ import annotations

import numpy as np
from eval.metrics import evaluate_mot_sequence


def _make_seq(tracks_dict):
    """Helper converting {frame: [(id, x1, y1, x2, y2), ...]} to dict of arrays."""
    out = {}
    for f, rows in tracks_dict.items():
        out[f] = np.array([[r[0], r[1], r[2], r[3], r[4], 1.0] for r in rows], dtype=np.float64)
    return out


def test_perfect_tracking_gives_100_across_all_metrics() -> None:
    gt = _make_seq(
        {
            t: [(1, 10 + 5 * t, 20, 50 + 5 * t, 120), (2, 300 - 3 * t, 50, 340 - 3 * t, 150)]
            for t in range(1, 21)
        }
    )
    # Different ID labels (101, 102) must still score 100% due to ID permutation invariance
    pred = _make_seq(
        {
            t: [(101, 10 + 5 * t, 20, 50 + 5 * t, 120), (102, 300 - 3 * t, 50, 340 - 3 * t, 150)]
            for t in range(1, 21)
        }
    )
    m = evaluate_mot_sequence(gt, pred)
    assert np.isclose(m.HOTA, 100.0, atol=1e-4)
    assert np.isclose(m.DetA, 100.0, atol=1e-4)
    assert np.isclose(m.AssA, 100.0, atol=1e-4)
    assert np.isclose(m.MOTA, 100.0, atol=1e-4)
    assert np.isclose(m.IDF1, 100.0, atol=1e-4)
    assert m.IDSW == 0
    assert m.FP == 0 and m.FN == 0


def test_exact_mid_sequence_id_switch_analytical() -> None:
    # Single GT track for 20 frames; tracker switches from ID 1 (frames 1..10) to ID 2 (frames 11..20)
    gt = _make_seq({t: [(1, 100 + 2 * t, 100, 150 + 2 * t, 200)] for t in range(1, 21)})
    pred = _make_seq(
        {
            t: [(1 if t <= 10 else 2, 100 + 2 * t, 100, 150 + 2 * t, 200)]
            for t in range(1, 21)
        }
    )
    m = evaluate_mot_sequence(gt, pred)
    # Analytically:
    #   TP=20, FP=0, FN=0, IDSW=1 => MOTA = 1 - 1/20 = 95.0%
    #   IDF1: IDTP=10, IDFP=10, IDFN=10 => IDF1 = 20 / 40 = 50.0%
    #   DetA = 100.0% (perfect boxes)
    #   AssA: for every TP frame, TPA=10, gt_count=20, pred_count=10 => AssIoU = 10 / (20+10-10) = 0.5 => AssA = 50.0%
    #   HOTA = sqrt(1.0 * 0.5) = 70.7107%
    assert m.IDSW == 1
    assert np.isclose(m.MOTA, 95.0, atol=1e-4)
    assert np.isclose(m.IDF1, 50.0, atol=1e-4)
    assert np.isclose(m.DetA, 100.0, atol=1e-4)
    assert np.isclose(m.AssA, 50.0, atol=1e-4)
    assert np.isclose(m.HOTA, 100.0 * np.sqrt(0.5), atol=1e-3)
