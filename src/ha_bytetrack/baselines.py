"""Faithful baseline Multi-Object Trackers for fair comparative benchmarking.

Implements:
  1. SORTTracker       (Bewley et al., ICIP 2016)
  2. ByteTrackTracker  (Zhang et al., ECCV 2022) -- faithful to FoundationVision/ByteTrack
  3. OCSORTTracker     (Cao et al., CVPR 2023) -- OCM + OCR + ORU
  4. BoTSORTLiteTracker (Aharon et al., 2022) -- ByteTrack + Sparse Optical Flow CMC
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np

from .ha_bytetrack import HAByteTrack, HAByteTrackConfig
from .kalman import KalmanFilter
from .matching import iou_cost_matrix, linear_assignment, ocm_angle_cost
from .track import STrack, TrackState


class SORTTracker:
    """Simple Online and Realtime Tracking (Bewley et al., ICIP 2016).

    Single-stage IoU matching on high-confidence detections using a standard
    constant-velocity Kalman Filter.
    """

    def __init__(
        self,
        det_thresh: float = 0.50,
        iou_thresh: float = 0.30,
        max_age: int = 15,
        min_hits: int = 2,
    ) -> None:
        self.det_thresh = float(det_thresh)
        self.match_thresh = 1.0 - float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.reset()

    def reset(self) -> None:
        self.frame_id = 0
        self._next_id = 1
        self.tracks: List[STrack] = []
        self.kf = KalmanFilter()

    def update(
        self,
        detections: np.ndarray,
        frame: Optional[np.ndarray] = None,
        cmc_matrix: Optional[np.ndarray] = None,
    ) -> List[STrack]:
        del frame, cmc_matrix
        self.frame_id += 1

        dets = np.asarray(detections, dtype=np.float64)
        if dets.size == 0:
            dets = np.empty((0, 5), dtype=np.float64)
        elif dets.ndim == 1:
            dets = dets.reshape(1, -1)

        keep = dets[:, 4] >= self.det_thresh
        dets = dets[keep]
        det_boxes = dets[:, :4]
        det_scores = dets[:, 4]

        # Predict all active tracks
        STrack.multi_predict(self.tracks, self.kf)

        if self.tracks and len(det_boxes) > 0:
            trk_boxes = np.asarray([t.tlbr for t in self.tracks], dtype=np.float64)
            cost = iou_cost_matrix(trk_boxes, det_boxes)
            matches, u_trks, u_dets = linear_assignment(cost, thresh=self.match_thresh)
        else:
            matches = np.empty((0, 2), dtype=int)
            u_trks = np.arange(len(self.tracks), dtype=int)
            u_dets = np.arange(len(det_boxes), dtype=int)

        for r, c in matches:
            t = self.tracks[r]
            t.update(
                STrack.tlbr_to_tlwh(det_boxes[c]),
                float(det_scores[c]),
                self.frame_id,
                use_nsa=False,
                use_oru=False,
            )

        for c in u_dets:
            nt = STrack(STrack.tlbr_to_tlwh(det_boxes[c]), float(det_scores[c]))
            nt.activate(
                self.kf,
                frame_id=self.frame_id,
                track_id=self._next_id,
                force_active=(self.frame_id <= self.min_hits),
            )
            self._next_id += 1
            self.tracks.append(nt)

        # Prune stale tracks
        alive: List[STrack] = []
        outputs: List[STrack] = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
                if t.time_since_update == 0 and (
                    t.tracklet_len >= self.min_hits - 1 or self.frame_id <= self.min_hits
                ):
                    outputs.append(t)
        self.tracks = alive
        return outputs


class ByteTrackTracker(HAByteTrack):
    """Canonical ByteTrack (Zhang et al., ECCV 2022).

    Exact reproduction of FoundationVision/ByteTrack's BYTE two-stage
    association algorithm with standard KF, fixed high/low score split,
    score-fused Stage-1 IoU, and Stage-2 low-score IoU rescue.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.60,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        second_match_thresh: float = 0.50,
    ) -> None:
        cfg = HAByteTrackConfig(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            second_match_thresh=second_match_thresh,
            unconfirmed_match_thresh=0.70,
            use_nsa_kf=False,
            use_oadt=False,
            use_ocm=False,
            use_oru=False,
            use_ocr=False,
            use_diou=False,
            use_cmc=False,
            use_nested_suppression=False,
        )
        super().__init__(cfg)


class OCSORTTracker:
    """Observation-Centric SORT (Cao et al., CVPR 2023).

    High-confidence detections only (canonical OC-SORT without BYTE Stage-2),
    featuring Observation-Centric Momentum (OCM), Observation-Centric Recovery
    (OCR) against last observation, and Observation-Centric Re-Update (ORU).
    """

    def __init__(
        self,
        det_thresh: float = 0.50,
        iou_thresh: float = 0.30,
        max_age: int = 30,
        min_hits: int = 2,
        delta_t: int = 3,
        inertia: float = 0.20,
    ) -> None:
        self.det_thresh = float(det_thresh)
        self.match_thresh = 1.0 - float(iou_thresh)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.delta_t = int(delta_t)
        self.inertia = float(inertia)
        self.reset()

    def reset(self) -> None:
        self.frame_id = 0
        self._next_id = 1
        self.tracks: List[STrack] = []
        self.kf = KalmanFilter()

    def update(
        self,
        detections: np.ndarray,
        frame: Optional[np.ndarray] = None,
        cmc_matrix: Optional[np.ndarray] = None,
    ) -> List[STrack]:
        del frame, cmc_matrix
        self.frame_id += 1

        dets = np.asarray(detections, dtype=np.float64)
        if dets.size == 0:
            dets = np.empty((0, 5), dtype=np.float64)
        elif dets.ndim == 1:
            dets = dets.reshape(1, -1)

        keep = dets[:, 4] >= self.det_thresh
        dets = dets[keep]
        det_boxes = dets[:, :4]
        det_scores = dets[:, 4]

        # Predict
        STrack.multi_predict(self.tracks, self.kf)

        # Stage 1: IoU + OCM velocity direction cost
        if self.tracks and len(det_boxes) > 0:
            trk_boxes = np.asarray([t.tlbr for t in self.tracks], dtype=np.float64)
            geo_cost = iou_cost_matrix(trk_boxes, det_boxes)

            vel_list, valid_list, prev_boxes = [], [], []
            for t in self.tracks:
                prev_obs = t.k_previous_obs(self.frame_id, self.delta_t)
                if t.velocity is not None and prev_obs is not None:
                    vel_list.append(t.velocity)
                    valid_list.append(True)
                    prev_boxes.append(prev_obs)
                else:
                    vel_list.append(np.zeros(2, dtype=np.float64))
                    valid_list.append(False)
                    prev_boxes.append(t.last_obs_tlbr)

            ang_cost = ocm_angle_cost(
                np.asarray(vel_list, dtype=np.float64),
                np.asarray(valid_list, dtype=bool),
                np.asarray(prev_boxes, dtype=np.float64),
                det_boxes,
                det_scores,
                weight=self.inertia,
            )
            matches_1, u_trks, u_dets = linear_assignment(
                geo_cost + ang_cost, thresh=self.match_thresh
            )
        else:
            matches_1 = np.empty((0, 2), dtype=int)
            u_trks = np.arange(len(self.tracks), dtype=int)
            u_dets = np.arange(len(det_boxes), dtype=int)

        for r, c in matches_1:
            t = self.tracks[r]
            t.update(
                STrack.tlbr_to_tlwh(det_boxes[c]),
                float(det_scores[c]),
                self.frame_id,
                use_nsa=False,
                use_oru=True,
            )

        # Stage 2 (OCR): Observation-Centric Recovery using last observed box
        if len(u_trks) > 0 and len(u_dets) > 0:
            last_obs = np.asarray(
                [self.tracks[i].last_obs_tlbr for i in u_trks], dtype=np.float64
            )
            rem_dets = det_boxes[u_dets]
            cost_ocr = iou_cost_matrix(last_obs, rem_dets)
            matches_2, u_trks_rel, u_dets_rel = linear_assignment(
                cost_ocr, thresh=self.match_thresh
            )
            for r_rel, c_rel in matches_2:
                t = self.tracks[u_trks[r_rel]]
                c_abs = u_dets[c_rel]
                t.update(
                    STrack.tlbr_to_tlwh(det_boxes[c_abs]),
                    float(det_scores[c_abs]),
                    self.frame_id,
                    use_nsa=False,
                    use_oru=True,
                )
            u_dets = u_dets[u_dets_rel]

        # Spawn new tracks
        for c in u_dets:
            nt = STrack(
                STrack.tlbr_to_tlwh(det_boxes[c]),
                float(det_scores[c]),
                delta_t=self.delta_t,
            )
            nt.activate(
                self.kf,
                frame_id=self.frame_id,
                track_id=self._next_id,
                force_active=(self.frame_id <= self.min_hits),
            )
            self._next_id += 1
            self.tracks.append(nt)

        alive: List[STrack] = []
        outputs: List[STrack] = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
                if t.time_since_update == 0 and (
                    t.tracklet_len >= self.min_hits - 1 or self.frame_id <= self.min_hits
                ):
                    outputs.append(t)
        self.tracks = alive
        return outputs


class BoTSORTLiteTracker(HAByteTrack):
    """Appearance-free BoT-SORT baseline (Aharon et al., 2022).

    Extends ByteTrack with Sparse Optical Flow Camera Motion Compensation (CMC)
    while omitting heavy Re-ID neural networks for fair real-time appearance-free
    comparison.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.60,
        track_buffer: int = 30,
        match_thresh: float = 0.80,
        second_match_thresh: float = 0.50,
    ) -> None:
        cfg = HAByteTrackConfig(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            match_thresh=match_thresh,
            second_match_thresh=second_match_thresh,
            unconfirmed_match_thresh=0.70,
            use_nsa_kf=False,
            use_oadt=False,
            use_ocm=False,
            use_oru=False,
            use_ocr=False,
            use_diou=False,
            use_cmc=True,
            use_nested_suppression=False,
        )
        super().__init__(cfg)
