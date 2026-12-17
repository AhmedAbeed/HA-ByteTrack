"""End-to-end integration tests for HA-ByteTrack and baseline trackers."""

from __future__ import annotations

import numpy as np
from ha_bytetrack import (
    BoTSORTLiteTracker,
    ByteTrackTracker,
    HAByteTrack,
    HAByteTrackConfig,
    OCSORTTracker,
    SORTTracker,
)
from eval.benchmark_suite import BENCHMARK_SPECS, generate_sequence
from eval.metrics import evaluate_mot_sequence


def test_all_trackers_run_cleanly_and_deterministically() -> None:
    spec = BENCHMARK_SPECS[0]
    spec_short = type(spec)(**{**spec.__dict__, "num_frames": 60, "num_objects": 8})
    seq = generate_sequence(spec_short, seed=7)

    trackers = [
        SORTTracker(),
        ByteTrackTracker(),
        OCSORTTracker(),
        BoTSORTLiteTracker(),
        HAByteTrack(HAByteTrackConfig()),
    ]

    for trk in trackers:
        preds = {}
        for f in range(1, spec_short.num_frames + 1):
            active = trk.update(seq.det_by_frame[f])
            preds[f] = (
                np.array([[t.track_id, *t.tlbr, t.score] for t in active], dtype=np.float64)
                if active
                else np.empty((0, 6), dtype=np.float64)
            )
        m = evaluate_mot_sequence(seq.gt_by_frame, preds)
        assert m.HOTA > 50.0
        assert m.MOTA > 50.0


def test_ha_bytetrack_handles_empty_frames() -> None:
    trk = HAByteTrack()
    for _ in range(5):
        out = trk.update(np.empty((0, 5), dtype=np.float64))
        assert out == []
    det = np.array([[100.0, 100.0, 140.0, 200.0, 0.9]])
    out1 = trk.update(det)
    out2 = trk.update(det + np.array([[4.0, 0.0, 4.0, 0.0, 0.0]]))
    assert len(out2) == 1
    assert out2[0].track_id == 1


def test_bytetrack_config_equivalence() -> None:
    """Disabling all HA-ByteTrack extensions must produce identical output to ByteTrackTracker."""
    spec = BENCHMARK_SPECS[1]
    spec_short = type(spec)(**{**spec.__dict__, "num_frames": 50, "num_objects": 10})
    seq = generate_sequence(spec_short, seed=13)

    t1 = ByteTrackTracker()
    t2 = HAByteTrack(
        HAByteTrackConfig(
            match_thresh=0.80,
            second_match_thresh=0.50,
            use_nsa_kf=False,
            use_oadt=False,
            use_ocm=False,
            use_oru=False,
            use_ocr=False,
            use_diou=False,
            use_cmc=False,
            use_nested_suppression=False,
        )
    )

    for f in range(1, spec_short.num_frames + 1):
        o1 = [(t.track_id, t.tlbr.round(4).tolist()) for t in t1.update(seq.det_by_frame[f])]
        o2 = [(t.track_id, t.tlbr.round(4).tolist()) for t in t2.update(seq.det_by_frame[f])]
        assert o1 == o2
