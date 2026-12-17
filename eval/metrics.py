"""Rigorous Multi-Object Tracking Evaluation Engine.

Implements standard, publication-grade MOT metrics:
  1. HOTA, DetA, AssA, LocA (Luiten et al., IJCV 2021) evaluated across all
     19 localization thresholds alpha in {0.05, 0.10, ..., 0.95}.
  2. CLEAR MOT: MOTA, MOTP, FP, FN, IDSW, Frag, Precision, Recall, MT, PT, ML
     (Bernardin & Stiefelhagen, EURASIP 2008).
  3. Identity Metrics: IDF1, IDP, IDR via global optimal bipartite assignment
     between ground-truth and tracker trajectories (Ristani et al., ECCV 2016).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from ha_bytetrack.matching import iou_batch


@dataclass
class MOTMetrics:
    """Container for complete MOT evaluation metrics on a sequence or split."""

    HOTA: float
    DetA: float
    AssA: float
    LocA: float
    MOTA: float
    MOTP: float
    IDF1: float
    IDP: float
    IDR: float
    IDSW: int
    Frag: int
    FP: int
    FN: int
    TP: int
    GT: int
    MT: int
    PT: int
    ML: int
    Precision: float
    Recall: float
    FPS: float = 0.0

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def _prepare_frame_dicts(
    gt_by_frame: Dict[int, np.ndarray],
    pred_by_frame: Dict[int, np.ndarray],
) -> Tuple[List[int], Dict[int, Tuple[np.ndarray, np.ndarray]], Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Normalize frame maps into {frame: (ids, tlbr_boxes)}."""
    all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    gt_clean: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    pred_clean: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for f in all_frames:
        g = gt_by_frame.get(f)
        if g is not None and len(g) > 0:
            arr = np.asarray(g, dtype=np.float64)
            gt_clean[f] = (arr[:, 0].astype(int), arr[:, 1:5])
        else:
            gt_clean[f] = (np.empty(0, dtype=int), np.empty((0, 4), dtype=np.float64))

        p = pred_by_frame.get(f)
        if p is not None and len(p) > 0:
            arr = np.asarray(p, dtype=np.float64)
            pred_clean[f] = (arr[:, 0].astype(int), arr[:, 1:5])
        else:
            pred_clean[f] = (np.empty(0, dtype=int), np.empty((0, 4), dtype=np.float64))

    return all_frames, gt_clean, pred_clean


def _compute_clear_and_idf1(
    all_frames: List[int],
    gt_clean: Dict[int, Tuple[np.ndarray, np.ndarray]],
    pred_clean: Dict[int, Tuple[np.ndarray, np.ndarray]],
    iou_thresh: float = 0.50,
) -> Dict[str, float | int]:
    """Compute exact CLEAR MOT (MOTA, MOTP, IDSW, Frag, MT/PT/ML) and IDF1."""
    # CLEAR MOT state
    last_matched_pred_for_gt: Dict[int, int] = {}
    gt_was_tracked_prev: Dict[int, bool] = {}
    gt_ever_tracked: Dict[int, bool] = {}

    gt_total_frames: Dict[int, int] = defaultdict(int)
    gt_tracked_frames: Dict[int, int] = defaultdict(int)

    # For IDF1 global bipartite matching: count matched frames between every (gid, pid)
    pair_overlap_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    pred_total_frames: Dict[int, int] = defaultdict(int)

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frag = 0
    iou_sum = 0.0

    for f in all_frames:
        g_ids, g_boxes = gt_clean[f]
        p_ids, p_boxes = pred_clean[f]

        n_g = len(g_ids)
        n_p = len(p_ids)
        total_gt += n_g

        for gid in g_ids:
            gt_total_frames[int(gid)] += 1
        for pid in p_ids:
            pred_total_frames[int(pid)] += 1

        if n_g == 0:
            total_fp += n_p
            continue
        if n_p == 0:
            total_fn += n_g
            for gid in g_ids:
                gt_was_tracked_prev[int(gid)] = False
            continue

        ious = iou_batch(g_boxes, p_boxes)

        # CLEAR MOT convention: first keep previously matched (gid, pid) pairs if IoU >= thresh
        matched_g = set()
        matched_p = set()
        frame_matches: List[Tuple[int, int, float]] = []

        p_id_to_col = {int(pid): j for j, pid in enumerate(p_ids)}
        for i, gid in enumerate(g_ids):
            gid_int = int(gid)
            prev_pid = last_matched_pred_for_gt.get(gid_int)
            if prev_pid is not None and prev_pid in p_id_to_col:
                j = p_id_to_col[prev_pid]
                if ious[i, j] >= iou_thresh and j not in matched_p:
                    matched_g.add(i)
                    matched_p.add(j)
                    frame_matches.append((i, j, float(ious[i, j])))

        # Match remaining GT and Pred via Hungarian maximizing IoU
        rem_g = [i for i in range(n_g) if i not in matched_g]
        rem_p = [j for j in range(n_p) if j not in matched_p]
        if rem_g and rem_p:
            sub_iou = ious[np.ix_(rem_g, rem_p)]
            # Mask invalid pairs with high cost
            cost = np.where(sub_iou >= iou_thresh, 1.0 - sub_iou, 1e5)
            r_ind, c_ind = linear_sum_assignment(cost)
            for r, c in zip(r_ind, c_ind):
                gi, pj = rem_g[r], rem_p[c]
                if ious[gi, pj] >= iou_thresh:
                    matched_g.add(gi)
                    matched_p.add(pj)
                    frame_matches.append((gi, pj, float(ious[gi, pj])))

        tp_f = len(frame_matches)
        fp_f = n_p - tp_f
        fn_f = n_g - tp_f
        total_tp += tp_f
        total_fp += fp_f
        total_fn += fn_f

        matched_g_ids_this_frame = set()
        for gi, pj, val in frame_matches:
            gid = int(g_ids[gi])
            pid = int(p_ids[pj])
            matched_g_ids_this_frame.add(gid)
            iou_sum += val
            gt_tracked_frames[gid] += 1
            pair_overlap_counts[(gid, pid)] += 1

            # Identity switch: GT was previously matched to a different tracker ID
            if gid in last_matched_pred_for_gt and last_matched_pred_for_gt[gid] != pid:
                total_idsw += 1
            # Fragmentation: GT had been tracked earlier, lost in previous frame, now recovered
            if gt_ever_tracked.get(gid, False) and not gt_was_tracked_prev.get(gid, False):
                total_frag += 1

            last_matched_pred_for_gt[gid] = pid
            gt_ever_tracked[gid] = True
            gt_was_tracked_prev[gid] = True

        for gid in g_ids:
            gid_int = int(gid)
            if gid_int not in matched_g_ids_this_frame:
                gt_was_tracked_prev[gid_int] = False

    # MT / PT / ML
    mt = pt = ml = 0
    for gid, n_frames in gt_total_frames.items():
        ratio = gt_tracked_frames.get(gid, 0) / max(n_frames, 1)
        if ratio >= 0.80:
            mt += 1
        elif ratio < 0.20:
            ml += 1
        else:
            pt += 1

    # Global IDF1 bipartite assignment (Ristani et al., ECCV 2016)
    unique_gids = sorted(gt_total_frames.keys())
    unique_pids = sorted(pred_total_frames.keys())
    if unique_gids and unique_pids:
        g_idx = {g: i for i, g in enumerate(unique_gids)}
        p_idx = {p: j for j, p in enumerate(unique_pids)}
        # Build global TP count matrix (each pair matched at IoU >= 0.50)
        # Note: strictly in Ristani et al., pair_matches[g, p] counts frames where
        # (g, p) has IoU >= 0.50 (bijectively matched if g->p is assigned globally).
        # Let's compute exact Ristani pairwise valid matches directly for mathematical fidelity!
        ristani_tp = np.zeros((len(unique_gids), len(unique_pids)), dtype=np.float64)
        for f in all_frames:
            g_ids_f, g_boxes_f = gt_clean[f]
            p_ids_f, p_boxes_f = pred_clean[f]
            if len(g_ids_f) == 0 or len(p_ids_f) == 0:
                continue
            ious_f = iou_batch(g_boxes_f, p_boxes_f)
            valid_pairs = np.argwhere(ious_f >= iou_thresh)
            for gi, pj in valid_pairs:
                ristani_tp[g_idx[int(g_ids_f[gi])], p_idx[int(p_ids_f[pj])]] += 1.0

        # Maximize total IDTP across bijective (GT_id <-> Pred_id) matching
        r_ind, c_ind = linear_sum_assignment(-ristani_tp)
        idtp = float(ristani_tp[r_ind, c_ind].sum())
    else:
        idtp = 0.0

    total_pred = sum(pred_total_frames.values())
    idfn = max(0.0, float(total_gt) - idtp)
    idfp = max(0.0, float(total_pred) - idtp)

    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2.0 * idtp + idfp + idfn) > 0 else 0.0
    idp = (idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
    idr = (idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(total_gt, 1)
    motp = iou_sum / max(total_tp, 1)
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)

    return {
        "MOTA": 100.0 * mota,
        "MOTP": 100.0 * motp,
        "IDF1": 100.0 * idf1,
        "IDP": 100.0 * idp,
        "IDR": 100.0 * idr,
        "IDSW": int(total_idsw),
        "Frag": int(total_frag),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "TP": int(total_tp),
        "GT": int(total_gt),
        "MT": int(mt),
        "PT": int(pt),
        "ML": int(ml),
        "Precision": 100.0 * precision,
        "Recall": 100.0 * recall,
    }


def _compute_hota(
    all_frames: List[int],
    gt_clean: Dict[int, Tuple[np.ndarray, np.ndarray]],
    pred_clean: Dict[int, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    """Compute exact HOTA, DetA, AssA, and LocA across 19 alpha thresholds (0.05..0.95).

    Follows Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object
    Tracking", IJCV 2021 (matching TrackEval's reference formulation).
    """
    alphas = np.arange(0.05, 0.99, 0.05)  # 19 thresholds: 0.05, 0.10, ..., 0.95

    # Map IDs to compact contiguous integer indices
    all_gids = sorted({int(gid) for f in all_frames for gid in gt_clean[f][0]})
    all_pids = sorted({int(pid) for f in all_frames for pid in pred_clean[f][0]})
    num_g = len(all_gids)
    num_p = len(all_pids)

    if num_g == 0 or num_p == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 0.0}

    g_map = {g: i for i, g in enumerate(all_gids)}
    p_map = {p: j for j, p in enumerate(all_pids)}

    # Precompute frame IoU matrices and global potential matches for TrackEval tie-breaking
    frame_data = []
    potential_matches = np.zeros((num_g, num_p), dtype=np.float64)
    gt_id_count = np.zeros(num_g, dtype=np.float64)
    pred_id_count = np.zeros(num_p, dtype=np.float64)

    for f in all_frames:
        g_ids, g_boxes = gt_clean[f]
        p_ids, p_boxes = pred_clean[f]
        g_idx = np.array([g_map[int(g)] for g in g_ids], dtype=int)
        p_idx = np.array([p_map[int(p)] for p in p_ids], dtype=int)
        gt_id_count[g_idx] += 1.0
        pred_id_count[p_idx] += 1.0

        if len(g_idx) > 0 and len(p_idx) > 0:
            sim = iou_batch(g_boxes, p_boxes)
            # Potential global alignment score (TrackEval Eq. 10)
            potential_matches[np.ix_(g_idx, p_idx)] += sim
        else:
            sim = np.empty((len(g_idx), len(p_idx)), dtype=np.float64)
        frame_data.append((g_idx, p_idx, sim))

    # Global alignment matrix in [0, 1] used to break localization ties in favor of consistent IDs
    denom = gt_id_count[:, None] + pred_id_count[None, :] - potential_matches
    global_alignment = potential_matches / np.maximum(denom, 1e-9)

    hota_list = []
    deta_list = []
    assa_list = []
    loca_list = []

    for alpha in alphas:
        tp_total = 0
        fp_total = 0
        fn_total = 0
        loc_sum = 0.0

        # Track actual matches per (gt_id, pred_id) at this alpha
        tpa_mat = np.zeros((num_g, num_p), dtype=np.float64)

        for g_idx, p_idx, sim in frame_data:
            n_g, n_p = len(g_idx), len(p_idx)
            if n_g == 0:
                fp_total += n_p
                continue
            if n_p == 0:
                fn_total += n_g
                continue

            # Score matrix following TrackEval: alignment + tiny localization preference
            ga_sub = global_alignment[np.ix_(g_idx, p_idx)]
            score = np.where(sim >= alpha - 1e-9, ga_sub + 1e-4 * sim, -1e5)
            r_ind, c_ind = linear_sum_assignment(-score)

            matched_count = 0
            for r, c in zip(r_ind, c_ind):
                if sim[r, c] >= alpha - 1e-9:
                    matched_count += 1
                    loc_sum += float(sim[r, c])
                    tpa_mat[g_idx[r], p_idx[c]] += 1.0

            tp_total += matched_count
            fn_total += n_g - matched_count
            fp_total += n_p - matched_count

        if tp_total == 0:
            deta = 0.0
            assa = 0.0
            loca = 0.0
            hota = 0.0
        else:
            deta = tp_total / float(tp_total + fn_total + fp_total)
            loca = loc_sum / float(tp_total)
            # For each pair (g, p) with tpa > 0:
            # Jaccard_A(g, p) = tpa / (gt_count[g] + pred_count[p] - tpa)
            nz = tpa_mat > 0
            tpa_nz = tpa_mat[nz]
            g_rows, p_cols = np.where(nz)
            ass_denom = gt_id_count[g_rows] + pred_id_count[p_cols] - tpa_nz
            ass_iou = tpa_nz / np.maximum(ass_denom, 1e-9)
            # Weighted average over every TP detection (each pair (g,p) occurs tpa_nz times)
            assa = float(np.sum(tpa_nz * ass_iou)) / float(tp_total)
            hota = float(np.sqrt(max(0.0, deta * assa)))

        deta_list.append(deta)
        assa_list.append(assa)
        loca_list.append(loca)
        hota_list.append(hota)

    return {
        "HOTA": 100.0 * float(np.mean(hota_list)),
        "DetA": 100.0 * float(np.mean(deta_list)),
        "AssA": 100.0 * float(np.mean(assa_list)),
        "LocA": 100.0 * float(np.mean(loca_list)),
    }


def evaluate_mot_sequence(
    gt_by_frame: Dict[int, np.ndarray],
    pred_by_frame: Dict[int, np.ndarray],
    fps: float = 0.0,
) -> MOTMetrics:
    """Evaluate a single sequence returning complete HOTA + CLEAR MOT + IDF1 metrics.

    Inputs map frame_id -> array of shape (N, >=5) with columns [id, x1, y1, x2, y2, ...].
    """
    all_frames, gt_clean, pred_clean = _prepare_frame_dicts(gt_by_frame, pred_by_frame)
    clear_idf1 = _compute_clear_and_idf1(all_frames, gt_clean, pred_clean, iou_thresh=0.50)
    hota_dict = _compute_hota(all_frames, gt_clean, pred_clean)

    return MOTMetrics(
        HOTA=hota_dict["HOTA"],
        DetA=hota_dict["DetA"],
        AssA=hota_dict["AssA"],
        LocA=hota_dict["LocA"],
        MOTA=float(clear_idf1["MOTA"]),
        MOTP=float(clear_idf1["MOTP"]),
        IDF1=float(clear_idf1["IDF1"]),
        IDP=float(clear_idf1["IDP"]),
        IDR=float(clear_idf1["IDR"]),
        IDSW=int(clear_idf1["IDSW"]),
        Frag=int(clear_idf1["Frag"]),
        FP=int(clear_idf1["FP"]),
        FN=int(clear_idf1["FN"]),
        TP=int(clear_idf1["TP"]),
        GT=int(clear_idf1["GT"]),
        MT=int(clear_idf1["MT"]),
        PT=int(clear_idf1["PT"]),
        ML=int(clear_idf1["ML"]),
        Precision=float(clear_idf1["Precision"]),
        Recall=float(clear_idf1["Recall"]),
        FPS=float(fps),
    )


def aggregate_mot_metrics(metrics_list: List[MOTMetrics]) -> MOTMetrics:
    """Aggregate MOT metrics across multiple sequences (mean HOTA/IDF1 + pooled CLEAR MOT)."""
    if not metrics_list:
        raise ValueError("metrics_list cannot be empty")

    gt_sum = sum(m.GT for m in metrics_list)
    tp_sum = sum(m.TP for m in metrics_list)
    fp_sum = sum(m.FP for m in metrics_list)
    fn_sum = sum(m.FN for m in metrics_list)
    idsw_sum = sum(m.IDSW for m in metrics_list)
    frag_sum = sum(m.Frag for m in metrics_list)
    mt_sum = sum(m.MT for m in metrics_list)
    pt_sum = sum(m.PT for m in metrics_list)
    ml_sum = sum(m.ML for m in metrics_list)

    pooled_mota = 100.0 * (1.0 - (fn_sum + fp_sum + idsw_sum) / max(gt_sum, 1))
    pooled_prec = 100.0 * tp_sum / max(tp_sum + fp_sum, 1)
    pooled_rec = 100.0 * tp_sum / max(gt_sum, 1)
    weighted_motp = sum(m.MOTP * m.TP for m in metrics_list) / max(tp_sum, 1)

    return MOTMetrics(
        HOTA=float(np.mean([m.HOTA for m in metrics_list])),
        DetA=float(np.mean([m.DetA for m in metrics_list])),
        AssA=float(np.mean([m.AssA for m in metrics_list])),
        LocA=float(np.mean([m.LocA for m in metrics_list])),
        MOTA=float(pooled_mota),
        MOTP=float(weighted_motp),
        IDF1=float(np.mean([m.IDF1 for m in metrics_list])),
        IDP=float(np.mean([m.IDP for m in metrics_list])),
        IDR=float(np.mean([m.IDR for m in metrics_list])),
        IDSW=int(idsw_sum),
        Frag=int(frag_sum),
        FP=int(fp_sum),
        FN=int(fn_sum),
        TP=int(tp_sum),
        GT=int(gt_sum),
        MT=int(mt_sum),
        PT=int(pt_sum),
        ML=int(ml_sum),
        Precision=float(pooled_prec),
        Recall=float(pooled_rec),
        FPS=float(np.mean([m.FPS for m in metrics_list])),
    )
