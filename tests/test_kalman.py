"""Unit tests for Standard KF, NSA-KF, and Observation-Centric Re-Update (ORU)."""

from __future__ import annotations

import numpy as np
from ha_bytetrack.kalman import KalmanFilter, NSAKalmanFilter, apply_oru


def test_standard_kalman_constant_velocity() -> None:
    kf = KalmanFilter()
    z0 = np.array([100.0, 200.0, 0.5, 100.0])
    mean, cov = kf.initiate(z0)

    # Feed exact constant-velocity observations (+5 px/frame in x, -2 px/frame in y)
    for t in range(1, 15):
        mean, cov = kf.predict(mean, cov)
        z = np.array([100.0 + 5.0 * t, 200.0 - 2.0 * t, 0.5, 100.0])
        mean, cov = kf.update(mean, cov, z)

    assert np.isclose(mean[4], 5.0, atol=0.35)
    assert np.isclose(mean[5], -2.0, atol=0.35)
    assert np.allclose(cov, cov.T, atol=1e-9)


def test_multi_predict_matches_single_predict() -> None:
    kf = KalmanFilter()
    m1, c1 = kf.initiate(np.array([50.0, 80.0, 0.4, 90.0]))
    m2, c2 = kf.initiate(np.array([250.0, 180.0, 0.5, 120.0]))
    m1[4:6] = [3.0, -1.5]
    m2[4:6] = [-2.0, 2.5]

    nm1, nc1 = kf.predict(m1, c1)
    nm2, nc2 = kf.predict(m2, c2)

    bm, bc = kf.multi_predict(np.stack([m1, m2]), np.stack([c1, c2]))
    assert np.allclose(bm[0], nm1, atol=1e-9)
    assert np.allclose(bm[1], nm2, atol=1e-9)
    assert np.allclose(bc[0], nc1, atol=1e-9)
    assert np.allclose(bc[1], nc2, atol=1e-9)


def test_nsa_kf_attenuates_low_confidence_jitter() -> None:
    nsa = NSAKalmanFilter(beta_min=0.25, alpha=3.0, gamma=1.5)
    assert nsa.noise_scale(0.95) < nsa.noise_scale(0.50) < nsa.noise_scale(0.15)

    # Start from well-established rightward velocity
    mean, cov = nsa.initiate(np.array([100.0, 200.0, 0.45, 100.0]))
    for t in range(1, 10):
        mean, cov = nsa.predict(mean, cov)
        mean, cov = nsa.update(
            mean, cov, np.array([100.0 + 4.0 * t, 200.0, 0.45, 100.0]), confidence=0.90
        )

    # Inject a noisy occluded jump (+18 px error)
    pred_m, pred_c = nsa.predict(mean, cov)
    noisy_z = np.array([pred_m[0] + 18.0, pred_m[1] - 12.0, 0.45, 100.0])

    m_high, _ = nsa.update(pred_m, pred_c, noisy_z, confidence=0.92)
    m_low, _ = nsa.update(pred_m, pred_c, noisy_z, confidence=0.18)

    # Low-confidence update must pull the state significantly less toward the noisy outlier
    shift_high = np.linalg.norm(m_high[:2] - pred_m[:2])
    shift_low = np.linalg.norm(m_low[:2] - pred_m[:2])
    assert shift_low < 0.65 * shift_high


def test_oru_recovers_velocity_after_occlusion_turn() -> None:
    kf = NSAKalmanFilter()
    mean, cov = kf.initiate(np.array([100.0, 200.0, 0.45, 100.0]))
    for t in range(1, 8):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(
            mean, cov, np.array([100.0 + 4.0 * t, 200.0, 0.45, 100.0]), confidence=0.9
        )

    saved_m, saved_c = mean.copy(), cov.copy()
    last_obs = np.array([128.0, 200.0, 0.45, 100.0])

    # Target turned sharply downward during a 6-frame occlusion
    re_obs = np.array([128.0, 236.0, 0.45, 100.0])  # dy = +6 px/frame over 6 frames

    # Compare naive multi-step drift update vs ORU replay
    drift_m, drift_c = saved_m.copy(), saved_c.copy()
    for _ in range(6):
        drift_m, drift_c = kf.predict(drift_m, drift_c)
    drift_m, _ = kf.update(drift_m, drift_c, re_obs, confidence=0.85)

    oru_m, oru_c = apply_oru(
        kf, saved_m, saved_c, last_obs, re_obs, frame_gap=6, new_confidence=0.85
    )

    # ORU velocity should point much closer to true (0, +6) than naive KF drift
    true_vel = np.array([0.0, 6.0])
    err_oru = np.linalg.norm(oru_m[4:6] - true_vel)
    err_drift = np.linalg.norm(drift_m[4:6] - true_vel)
    assert err_oru < err_drift
    assert np.allclose(oru_c, oru_c.T, atol=1e-9)
