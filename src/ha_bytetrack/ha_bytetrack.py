"""HA-ByteTrack: Hybrid Adaptive ByteTrack Multi-Object Tracker.

Combines four complementary, appearance-free enhancements on top of ByteTrack's
two-stage detection association paradigm:
  1. Noise-Scale Adaptive Kalman Filter (NSA-KF): modulates measurement noise
     covariance R_tilde_k = (beta_min + alpha * (1 - c_k)^gamma) * R_k so
     rescued low-confidence detections preserve track continuity without
     corrupting target velocity estimates.
  2. Occlusion-Aware Dynamic Thresholding (OADT): adapts the high/low confidence
     partition threshold smoothly to scene-wide confidence shifts (blur, dim
     lighting) and local crowd overlap ratios rho_j while keeping birth criteria
     strict to avoid false-positive tracks.
  3. Observation-Centric Momentum, Recovery, and Re-Update (OCM / OCR / ORU):
     incorporates observation-based motion direction consistency in Stage 1,
     adds Stage-3 last-observation recovery for tracks whose Kalman state drifted
     during occlusion, and replays interpolated virtual observations via ORU
     upon re-activation.
  4. Distance-IoU (DIoU) geometric cost & Sparse Optical Flow CMC: resolves
     zero-overlap fast/non-linear displacements and compensates moving cameras.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .cmc import SparseOptFlowCMC
from .kalman import KalmanFilter, NSAKalmanFilter
from .matching import (
    diou_cost_matrix,
    fuse_score,
    iou_batch,
    iou_cost_matrix,
    linear_assignment,
    ocm_angle_cost,
)
from .track import STrack, TrackState


@dataclass
class HAByteTrackConfig:
    """Configuration for HA-ByteTrack (supports exact component ablations)."""

    # Core ByteTrack thresholds
    track_high_thresh: float = 0.50
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.60
    track_buffer: int = 30
    match_thresh: float = 0.85
    second_match_thresh: float = 0.55
    unconfirmed_match_thresh: float = 0.70

    # Module 1: NSA-KF (fine-tuned across 6-regime MOT suite)
    use_nsa_kf: bool = True
    nsa_beta_min: float = 0.20
    nsa_alpha: float = 5.2
    nsa_gamma: float = 1.5

    # Module 2: Occlusion-Aware Dynamic Thresholding (OADT)
    use_oadt: bool = True
    oadt_ema: float = 0.85
    oadt_ref_conf: float = 0.72
    oadt_scene_gain: float = 0.70
    oadt_occ_gain: float = 0.25
    oadt_min_thresh: float = 0.22
    oadt_max_thresh: float = 0.65
    dup_iou_thresh: float = 0.75

    # Module 3: OCM + OCR + ORU
    use_ocm: bool = True
    ocm_delta_t: int = 3
    ocm_weight: float = 0.10
    use_oru: bool = True
    use_ocr: bool = True
    ocr_thresh: float = 0.75

    # Module 4: Distance-IoU + Sparse CMC
    use_diou: bool = True
    diou_weight: float = 0.05
    scale_weight: float = 0.06
    use_cmc: bool = True
    cmc_downscale: float = 2.0

    # Nested sub-part containment suppression (eliminates body-part duplicate IDs)
    use_nested_suppression: bool = True
    use_closeup_limb_suppression: bool = False
    dup_contain_thresh: float = 0.82
    nested_prune_contain: float = 0.85
    nested_prune_score_ratio: float = 0.65
    nested_prune_max_score: float = 0.55
    nested_prune_frames: int = 3

    @classmethod
    def load_calibrated(
        cls, path: str | Path = Path("data/learned_tracker_config.json"), **overrides
    ) -> "HAByteTrackConfig":
        """Load calibrated all-around parameters from JSON if present, else defaults."""
        cfg_kwargs: Dict[str, object] = {}
        p = Path(path)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                learned = data.get("learned_params", {})
                valid_names = {f.name for f in fields(cls)}
                for k, v in learned.items():
                    if k in valid_names:
                        cfg_kwargs[k] = v
            except Exception:
                pass
        cfg_kwargs.update(overrides)
        return cls(**cfg_kwargs)


PRESET_CONFIGS: Dict[str, Callable[[], HAByteTrackConfig]] = {
    "Balanced (Auto)": lambda: HAByteTrackConfig.load_calibrated(),
    "Max Speed (Turbo)": lambda: HAByteTrackConfig.load_calibrated(
        use_cmc=False, track_buffer=25
    ),
    "Crowded / Occlusion": lambda: HAByteTrackConfig.load_calibrated(
        track_buffer=45,
        oadt_occ_gain=0.32,
        nsa_alpha=5.8,
        second_match_thresh=0.58,
    ),
    "Moving Camera": lambda: HAByteTrackConfig.load_calibrated(
        use_cmc=True,
        match_thresh=0.88,
        ocr_thresh=0.78,
        diou_weight=0.12,
    ),
    "Webcam (Close-Up)": lambda: HAByteTrackConfig.load_calibrated(
        use_cmc=False,
        use_closeup_limb_suppression=True,
        track_high_thresh=0.55,
        new_track_thresh=0.68,
        track_buffer=45,
        dup_contain_thresh=0.65,
        nested_prune_contain=0.68,
        nested_prune_score_ratio=0.92,
        nested_prune_max_score=0.85,
        nested_prune_frames=2,
    ),
}


class HAByteTrack:
    """Hybrid Adaptive ByteTrack tracker."""

    def __init__(self, config: Optional[HAByteTrackConfig] = None) -> None:
        self.cfg = config or HAByteTrackConfig()
        self.reset()

    def reset(self) -> None:
        """Reset tracker internal state for a new video sequence."""
        self.frame_id = 0
        self._next_id = 1
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []

        # Always instantiate NSAKalmanFilter so use_nsa_kf can be toggled live;
        # when use_nsa=False is passed to update(), noise_scale(None) == 1.0
        # matches standard KalmanFilter identically.
        self.kalman_filter: KalmanFilter = NSAKalmanFilter(
            beta_min=self.cfg.nsa_beta_min,
            alpha=self.cfg.nsa_alpha,
            gamma=self.cfg.nsa_gamma,
        )

        self.cmc = SparseOptFlowCMC(downscale=self.cfg.cmc_downscale)
        self.dynamic_frame_thresh = float(self.cfg.track_high_thresh)
        self.threshold_history: List[float] = []

    def _allocate_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def _partition_detections(
        self, boxes_tlbr: np.ndarray, scores: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Partition detections into high-confidence and low-confidence indices.

        With OADT enabled:
          - Scene-level threshold adapts smoothly via EMA when median/upper-quartile
            detection confidence drops (blur, low light, detector degradation).
          - Per-detection threshold relaxes locally when a box overlaps a higher-scoring
            detection (crowd occlusion indicator rho_j), allowing occluded true boxes
            into rich Stage-1 matching while preserving strict birth filtering later.

        Returns:
            (high_indices, low_indices, birth_eligible_mask_for_high)
        """
        valid_mask = scores >= self.cfg.track_low_thresh
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) == 0:
            self.threshold_history.append(self.dynamic_frame_thresh)
            return (
                np.empty(0, dtype=int),
                np.empty(0, dtype=int),
                np.empty(0, dtype=bool),
            )

        if not self.cfg.use_oadt:
            high_mask = scores >= self.cfg.track_high_thresh
            low_mask = (scores >= self.cfg.track_low_thresh) & (~high_mask)
            high_idx = np.where(high_mask)[0]
            low_idx = np.where(low_mask)[0]
            birth_ok = scores[high_idx] >= self.cfg.new_track_thresh
            self.threshold_history.append(self.cfg.track_high_thresh)
            return high_idx, low_idx, birth_ok

        # 1) Scene-level EMA adaptation based on 75th-percentile valid score
        valid_scores = scores[valid_idx]
        scene_conf = float(np.percentile(valid_scores, 75))
        drop = max(0.0, self.cfg.oadt_ref_conf - scene_conf)
        target_thresh = self.cfg.track_high_thresh - self.cfg.oadt_scene_gain * drop
        target_thresh = float(
            np.clip(target_thresh, self.cfg.oadt_min_thresh, self.cfg.oadt_max_thresh)
        )
        self.dynamic_frame_thresh = (
            self.cfg.oadt_ema * self.dynamic_frame_thresh
            + (1.0 - self.cfg.oadt_ema) * target_thresh
        )
        self.threshold_history.append(self.dynamic_frame_thresh)

        # 2) Local crowd-occlusion overlap ratio rho_j against higher-scoring boxes
        v_boxes = boxes_tlbr[valid_idx]
        if len(valid_idx) > 1:
            pairwise_iou = iou_batch(v_boxes, v_boxes)
            higher_mask = valid_scores[None, :] > valid_scores[:, None]
            occ_iou = np.where(higher_mask, pairwise_iou, 0.0)
            rho = occ_iou.max(axis=1)
        else:
            rho = np.zeros(len(valid_idx), dtype=np.float64)

        eff_thresh = np.maximum(
            self.cfg.oadt_min_thresh,
            self.dynamic_frame_thresh - self.cfg.oadt_occ_gain * rho,
        )

        is_high_local = valid_scores >= eff_thresh
        high_idx = valid_idx[is_high_local]
        low_idx = valid_idx[~is_high_local]

        # Dynamic birth threshold tracks scene drop conservatively so FPs don't explode
        eff_new_thresh = max(
            self.cfg.oadt_min_thresh + 0.12,
            self.cfg.new_track_thresh - 0.65 * self.cfg.oadt_scene_gain * drop,
        )
        birth_ok = scores[high_idx] >= eff_new_thresh
        return high_idx, low_idx, birth_ok

    def _geometric_cost(
        self, boxes_a: np.ndarray, boxes_b: np.ndarray
    ) -> np.ndarray:
        if self.cfg.use_diou:
            return diou_cost_matrix(
                boxes_a,
                boxes_b,
                dist_weight=self.cfg.diou_weight,
                scale_weight=self.cfg.scale_weight,
            )
        return iou_cost_matrix(boxes_a, boxes_b)

    def _build_stage1_cost(
        self,
        stracks: List[STrack],
        det_boxes: np.ndarray,
        det_scores: np.ndarray,
    ) -> np.ndarray:
        """Compute Stage-1 association cost: Geometric (DIoU/IoU) + OCM angular cost."""
        if not stracks or len(det_boxes) == 0:
            return np.empty((len(stracks), len(det_boxes)), dtype=np.float64)

        track_boxes = np.asarray([t.tlbr for t in stracks], dtype=np.float64)
        geo_cost = self._geometric_cost(track_boxes, det_boxes)

        if not self.cfg.use_diou:
            # ByteTrack fuses score into IoU cost when pure IoU is used
            geo_cost = fuse_score(geo_cost, det_scores)

        if self.cfg.use_ocm:
            vel_list = []
            valid_list = []
            prev_boxes = []
            for t in stracks:
                prev_obs = t.k_previous_obs(self.frame_id, self.cfg.ocm_delta_t)
                if t.velocity is not None and prev_obs is not None:
                    vel_list.append(t.velocity)
                    valid_list.append(True)
                    prev_boxes.append(prev_obs)
                else:
                    vel_list.append(np.zeros(2, dtype=np.float64))
                    valid_list.append(False)
                    prev_boxes.append(t.last_obs_tlbr)
            ang_cost = ocm_angle_cost(
                track_velocities=np.asarray(vel_list, dtype=np.float64),
                track_valid_vel=np.asarray(valid_list, dtype=bool),
                track_prev_boxes=np.asarray(prev_boxes, dtype=np.float64),
                det_boxes=det_boxes,
                det_scores=det_scores,
                weight=self.cfg.ocm_weight,
            )
            return geo_cost + ang_cost

        return geo_cost

    def update(
        self,
        detections: np.ndarray,
        frame: Optional[np.ndarray] = None,
        cmc_matrix: Optional[np.ndarray] = None,
    ) -> List[STrack]:
        """Process one frame of detections and return currently active tracked objects.

        Args:
            detections: Array of shape (N, 5) with [x1, y1, x2, y2, score].
            frame: Optional BGR/gray video frame for sparse optical flow CMC.
            cmc_matrix: Optional externally provided 2x3 affine warp matrix.

        Returns:
            List of active STrack objects in the current frame.
        """
        self.frame_id += 1
        activated_stracks: List[STrack] = []
        refind_stracks: List[STrack] = []
        lost_stracks: List[STrack] = []
        removed_stracks: List[STrack] = []

        dets = np.asarray(detections, dtype=np.float64)
        if dets.size == 0:
            dets = np.empty((0, 5), dtype=np.float64)
        elif dets.ndim == 1:
            dets = dets.reshape(1, -1)

        boxes_tlbr = dets[:, :4]
        scores = dets[:, 4]
        det_classes = (
            dets[:, 5].astype(int)
            if dets.shape[1] >= 6
            else np.zeros(len(dets), dtype=int)
        )

        # 1) Split confirmed vs unconfirmed active tracks
        unconfirmed: List[STrack] = []
        tracked_stracks: List[STrack] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        strack_pool = _joint_stracks(tracked_stracks, self.lost_stracks)

        # 2) Camera Motion Compensation (before prediction so predictions align with new frame)
        if self.cfg.use_cmc:
            if cmc_matrix is not None:
                H = np.asarray(cmc_matrix, dtype=np.float64)
            else:
                H = self.cmc.apply(frame, boxes_tlbr)
            if not np.allclose(H, np.eye(2, 3), atol=1e-5):
                for t in strack_pool:
                    t.apply_cmc(H)
                for t in unconfirmed:
                    t.apply_cmc(H)

        # 3) Vectorized Kalman prediction
        STrack.multi_predict(strack_pool, self.kalman_filter)
        STrack.multi_predict(unconfirmed, self.kalman_filter)

        # 4) Partition detections via OADT (or static ByteTrack split)
        high_idx, low_idx, high_birth_ok = self._partition_detections(boxes_tlbr, scores)
        high_boxes = boxes_tlbr[high_idx]
        high_scores = scores[high_idx]
        high_classes = det_classes[high_idx]
        low_boxes = boxes_tlbr[low_idx]
        low_scores = scores[low_idx]
        low_classes = det_classes[low_idx]

        # 5) Stage 1: Associate strack_pool with high-confidence detections
        cost_s1 = self._build_stage1_cost(strack_pool, high_boxes, high_scores)
        matches_s1, u_track_s1, u_det_high = linear_assignment(
            cost_s1, thresh=self.cfg.match_thresh
        )

        for itracked, idet in matches_s1:
            track = strack_pool[itracked]
            det_tlwh = STrack.tlbr_to_tlwh(high_boxes[idet])
            det_score = float(high_scores[idet])
            det_cls = int(high_classes[idet])
            if track.state == TrackState.Tracked:
                track.update(
                    det_tlwh,
                    det_score,
                    self.frame_id,
                    use_nsa=self.cfg.use_nsa_kf,
                    use_oru=False,
                    class_id=det_cls,
                )
                activated_stracks.append(track)
            else:
                track.re_activate(
                    det_tlwh,
                    det_score,
                    self.frame_id,
                    use_nsa=self.cfg.use_nsa_kf,
                    use_oru=self.cfg.use_oru,
                    class_id=det_cls,
                )
                refind_stracks.append(track)

        # 6) Stage 2 (BYTE low-score rescue): Unmatched Tracked tracks vs D_low
        r_tracked_stracks = [
            strack_pool[i]
            for i in u_track_s1
            if strack_pool[i].state == TrackState.Tracked
        ]
        u_lost_from_s1 = [
            strack_pool[i]
            for i in u_track_s1
            if strack_pool[i].state != TrackState.Tracked
        ]

        if r_tracked_stracks and len(low_boxes) > 0:
            r_boxes = np.asarray([t.tlbr for t in r_tracked_stracks], dtype=np.float64)
            cost_s2 = self._geometric_cost(r_boxes, low_boxes)
            matches_s2, u_track_s2, u_det_low = linear_assignment(
                cost_s2, thresh=self.cfg.second_match_thresh
            )
        else:
            matches_s2 = np.empty((0, 2), dtype=int)
            u_track_s2 = np.arange(len(r_tracked_stracks), dtype=int)
            u_det_low = np.arange(len(low_boxes), dtype=int)

        for itracked, idet in matches_s2:
            track = r_tracked_stracks[itracked]
            det_tlwh = STrack.tlbr_to_tlwh(low_boxes[idet])
            det_score = float(low_scores[idet])
            track.update(
                det_tlwh,
                det_score,
                self.frame_id,
                use_nsa=self.cfg.use_nsa_kf,
                use_oru=False,
                class_id=int(low_classes[idet]),
            )
            activated_stracks.append(track)

        unmatched_after_s2 = [r_tracked_stracks[i] for i in u_track_s2]

        # 7) Stage 3 (OCR): Observation-Centric Recovery against last confirmed observation
        #    Rescues tracks whose Kalman prediction drifted under sudden turns/occlusions.
        remaining_tracks_ocr = unmatched_after_s2 + u_lost_from_s1
        if self.cfg.use_ocr and remaining_tracks_ocr and len(u_det_high) > 0:
            rem_high_boxes = high_boxes[u_det_high]
            rem_high_scores = high_scores[u_det_high]
            rem_high_classes = high_classes[u_det_high]
            last_obs_boxes = np.asarray(
                [t.last_obs_tlbr for t in remaining_tracks_ocr], dtype=np.float64
            )
            cost_ocr = self._geometric_cost(last_obs_boxes, rem_high_boxes)
            matches_ocr, u_track_ocr, u_det_high_rel = linear_assignment(
                cost_ocr, thresh=self.cfg.ocr_thresh
            )

            for itracked, idet_rel in matches_ocr:
                track = remaining_tracks_ocr[itracked]
                det_tlwh = STrack.tlbr_to_tlwh(rem_high_boxes[idet_rel])
                det_score = float(rem_high_scores[idet_rel])
                det_cls = int(rem_high_classes[idet_rel])
                if track.state == TrackState.Tracked:
                    track.update(
                        det_tlwh,
                        det_score,
                        self.frame_id,
                        use_nsa=self.cfg.use_nsa_kf,
                        use_oru=self.cfg.use_oru,
                        class_id=det_cls,
                    )
                    activated_stracks.append(track)
                else:
                    track.re_activate(
                        det_tlwh,
                        det_score,
                        self.frame_id,
                        use_nsa=self.cfg.use_nsa_kf,
                        use_oru=self.cfg.use_oru,
                        class_id=det_cls,
                    )
                    refind_stracks.append(track)

            still_unmatched_tracks = [remaining_tracks_ocr[i] for i in u_track_ocr]
            u_det_high = u_det_high[u_det_high_rel]
        else:
            still_unmatched_tracks = remaining_tracks_ocr

        # Mark unmatched previously-tracked tracks as Lost
        for track in still_unmatched_tracks:
            if track.state == TrackState.Tracked:
                track.mark_lost()
                lost_stracks.append(track)

        # 8) Match unconfirmed (1-frame) tracks against remaining high-confidence detections
        if unconfirmed and len(u_det_high) > 0:
            rem_boxes = high_boxes[u_det_high]
            rem_scores = high_scores[u_det_high]
            rem_classes = high_classes[u_det_high]
            unc_boxes = np.asarray([t.tlbr for t in unconfirmed], dtype=np.float64)
            cost_unc = self._geometric_cost(unc_boxes, rem_boxes)
            matches_unc, u_unc, u_det_high_rel = linear_assignment(
                cost_unc, thresh=self.cfg.unconfirmed_match_thresh
            )
            for itracked, idet_rel in matches_unc:
                track = unconfirmed[itracked]
                det_tlwh = STrack.tlbr_to_tlwh(rem_boxes[idet_rel])
                track.update(
                    det_tlwh,
                    float(rem_scores[idet_rel]),
                    self.frame_id,
                    use_nsa=self.cfg.use_nsa_kf,
                    use_oru=False,
                    class_id=int(rem_classes[idet_rel]),
                )
                activated_stracks.append(track)
            for i in u_unc:
                unconfirmed[i].mark_removed()
                removed_stracks.append(unconfirmed[i])
            u_det_high = u_det_high[u_det_high_rel]
        else:
            for t in unconfirmed:
                t.mark_removed()
                removed_stracks.append(t)

        # 9) Initialize new tracks from remaining birth-eligible high-confidence detections
        current_active_tracks = activated_stracks + refind_stracks
        current_active_boxes = (
            np.asarray([t.tlbr for t in current_active_tracks], dtype=np.float64)
            if current_active_tracks
            else np.empty((0, 4), dtype=np.float64)
        )
        current_active_scores = (
            np.asarray([t.score for t in current_active_tracks], dtype=np.float64)
            if current_active_tracks
            else np.empty(0, dtype=np.float64)
        )
        current_active_classes = (
            np.asarray([t.class_id for t in current_active_tracks], dtype=int)
            if current_active_tracks
            else np.empty(0, dtype=int)
        )

        for idx_in_high in u_det_high:
            if not high_birth_ok[idx_in_high]:
                continue
            cand_box = high_boxes[idx_in_high]
            cand_score = float(high_scores[idx_in_high])
            cand_cls = int(high_classes[idx_in_high])

            if len(current_active_boxes) > 0:
                same_cls_mask = current_active_classes == cand_cls
                if self.cfg.use_oadt and np.any(same_cls_mask):
                    overlaps = iou_batch(cand_box[None, :], current_active_boxes[same_cls_mask])
                    if float(overlaps.max()) >= self.cfg.dup_iou_thresh:
                        continue
                if self.cfg.use_nested_suppression and np.any(same_cls_mask):
                    cand_area = max(
                        (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1]), 1.0
                    )
                    act_areas = np.maximum(
                        (current_active_boxes[:, 2] - current_active_boxes[:, 0])
                        * (current_active_boxes[:, 3] - current_active_boxes[:, 1]),
                        1.0,
                    )
                    xx1 = np.maximum(cand_box[0], current_active_boxes[:, 0])
                    yy1 = np.maximum(cand_box[1], current_active_boxes[:, 1])
                    xx2 = np.minimum(cand_box[2], current_active_boxes[:, 2])
                    yy2 = np.minimum(cand_box[3], current_active_boxes[:, 3])
                    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                    contain_ratios = inter / cand_area
                    nested_dup = (
                        same_cls_mask
                        & (contain_ratios >= self.cfg.dup_contain_thresh)
                        & (cand_area < 0.80 * act_areas)
                        & (cand_score < self.cfg.nested_prune_score_ratio * current_active_scores)
                        & (cand_score < self.cfg.nested_prune_max_score)
                    )
                    if np.any(nested_dup):
                        continue
                    if self.cfg.use_closeup_limb_suppression and cand_cls == 0:
                        act_w = np.maximum(current_active_boxes[:, 2] - current_active_boxes[:, 0], 1.0)
                        act_h = np.maximum(current_active_boxes[:, 3] - current_active_boxes[:, 1], 1.0)
                        x_gap = np.maximum(
                            0.0,
                            np.maximum(
                                cand_box[0] - current_active_boxes[:, 2],
                                current_active_boxes[:, 0] - cand_box[2],
                            ),
                        )
                        y_ov = np.maximum(0.0, yy2 - yy1)
                        limb_overlap = (
                            same_cls_mask
                            & (contain_ratios >= 0.35)
                            & (cand_area < 0.92 * act_areas)
                            & (cand_score <= current_active_scores + 0.05)
                        )
                        limb_side = (
                            same_cls_mask
                            & (x_gap <= 0.12 * np.maximum(act_w, 200.0))
                            & (y_ov > 0.0)
                            & (cand_box[1] >= current_active_boxes[:, 1] + 0.05 * act_h)
                            & (np.abs(cand_box[3] - current_active_boxes[:, 3]) <= 0.14 * act_h)
                            & (cand_area < 0.88 * act_areas)
                            & (cand_score < 0.90)
                        )
                        if np.any(limb_overlap | limb_side):
                            continue

            new_track = STrack(
                tlwh=STrack.tlbr_to_tlwh(cand_box),
                score=cand_score,
                delta_t=self.cfg.ocm_delta_t,
                class_id=cand_cls,
            )
            new_track.activate(
                self.kalman_filter,
                frame_id=self.frame_id,
                track_id=self._allocate_id(),
                force_active=(self.frame_id == 1),
            )
            activated_stracks.append(new_track)
            current_active_boxes = np.vstack([current_active_boxes, new_track.tlbr[None, :]])
            current_active_scores = np.append(current_active_scores, cand_score)
            current_active_classes = np.append(current_active_classes, cand_cls)

        # 10) Expire long-lost tracks
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.cfg.track_buffer:
                track.mark_removed()
                removed_stracks.append(track)

        # Update pools
        self.tracked_stracks = [
            t for t in self.tracked_stracks if t.state == TrackState.Tracked
        ]
        self.tracked_stracks = _joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = _joint_stracks(self.tracked_stracks, refind_stracks)

        # Prune weak sub-part tracks persistently nested inside a stronger active track
        if self.cfg.use_nested_suppression and len(self.tracked_stracks) > 1:
            self.tracked_stracks, pruned_nested = _prune_nested_stracks(
                self.tracked_stracks, self.cfg
            )
            removed_stracks.extend(pruned_nested)

        self.lost_stracks = _sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = _sub_stracks(self.lost_stracks, removed_stracks)
        self.removed_stracks.extend(removed_stracks)

        self.tracked_stracks, self.lost_stracks = _remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )

        return [t for t in self.tracked_stracks if t.is_activated]


def _joint_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    exists: Dict[int, bool] = {}
    res: List[STrack] = []
    for t in tlista:
        exists[t.track_id] = True
        res.append(t)
    for t in tlistb:
        if not exists.get(t.track_id, False):
            exists[t.track_id] = True
            res.append(t)
    return res


def _sub_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
    exclude = {t.track_id for t in tlistb}
    return [t for t in tlista if t.track_id not in exclude]


def _remove_duplicate_stracks(
    stracksa: List[STrack], stracksb: List[STrack], iou_dup_thresh: float = 0.85
) -> Tuple[List[STrack], List[STrack]]:
    if not stracksa or not stracksb:
        return stracksa, stracksb
    boxes_a = np.asarray([t.tlbr for t in stracksa], dtype=np.float64)
    boxes_b = np.asarray([t.tlbr for t in stracksb], dtype=np.float64)
    pdist = iou_cost_matrix(boxes_a, boxes_b)
    pairs = np.where(pdist < (1.0 - iou_dup_thresh))
    dupa, dupb = set(), set()
    for p, q in zip(pairs[0], pairs[1]):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.add(int(q))
        else:
            dupa.add(int(p))
    resa = [t for i, t in enumerate(stracksa) if i not in dupa]
    resb = [t for i, t in enumerate(stracksb) if i not in dupb]
    return resa, resb


def _prune_nested_stracks(
    stracks: List[STrack], cfg: HAByteTrackConfig
) -> Tuple[List[STrack], List[STrack]]:
    """Remove weak same-class tracks persistently contained inside a stronger, larger track."""
    n = len(stracks)
    if n <= 1:
        return stracks, []

    boxes = np.asarray([t.tlbr for t in stracks], dtype=np.float64)
    scores = np.asarray([t.score for t in stracks], dtype=np.float64)
    classes = np.asarray([t.class_id for t in stracks], dtype=int)
    areas = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1.0)

    xx1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    yy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    xx2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    yy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    contain = inter / areas[:, None]

    keep: List[STrack] = []
    removed: List[STrack] = []
    for i, trk in enumerate(stracks):
        is_nested = False
        for j in range(n):
            if i == j or classes[i] != classes[j]:
                continue
            if (
                areas[i] < 0.80 * areas[j]
                and contain[i, j] >= cfg.nested_prune_contain
                and scores[i] < cfg.nested_prune_score_ratio * scores[j]
                and scores[i] < cfg.nested_prune_max_score
            ):
                is_nested = True
                break
            if cfg.use_closeup_limb_suppression and classes[i] == 0:
                wj = max(float(boxes[j, 2] - boxes[j, 0]), 1.0)
                hj = max(float(boxes[j, 3] - boxes[j, 1]), 1.0)
                xg = max(0.0, max(float(boxes[i, 0] - boxes[j, 2]), float(boxes[j, 0] - boxes[i, 2])))
                yov = max(0.0, min(float(boxes[i, 3]), float(boxes[j, 3])) - max(float(boxes[i, 1]), float(boxes[j, 1])))
                limb_ov = (
                    areas[i] < 0.92 * areas[j]
                    and contain[i, j] >= 0.35
                    and scores[i] <= scores[j] + 0.05
                )
                limb_side = (
                    xg <= 0.12 * max(wj, 200.0)
                    and yov > 0.0
                    and boxes[i, 1] >= boxes[j, 1] + 0.05 * hj
                    and abs(float(boxes[i, 3] - boxes[j, 3])) <= 0.14 * hj
                    and areas[i] < 0.88 * areas[j]
                    and scores[i] < 0.90
                )
                if limb_ov or limb_side:
                    is_nested = True
                    break

        if is_nested:
            trk.nested_frames += 1
        else:
            trk.nested_frames = 0

        if trk.nested_frames >= cfg.nested_prune_frames:
            trk.mark_removed()
            removed.append(trk)
        else:
            keep.append(trk)

    return keep, removed
