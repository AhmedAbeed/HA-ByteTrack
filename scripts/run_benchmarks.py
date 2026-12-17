"""Master Multi-Regime MOT Benchmark Runner.

Evaluates five appearance-free real-time Multi-Object Trackers across all 6
MOT stress-test regimes over multiple random seeds (default: 5 seeds x 6 regimes
= 30 sequences, 9,000 frames per tracker):
  - SORT           (Bewley et al., ICIP 2016)
  - ByteTrack      (Zhang et al., ECCV 2022)
  - OC-SORT        (Cao et al., CVPR 2023)
  - BoT-SORT-Lite  (Aharon et al., 2022 - Motion + Sparse CMC)
  - HA-ByteTrack   (Proposed)

Outputs:
  - data/mot_stress_suite/<seq>/{gt/gt.txt, det/det.txt, seqinfo.ini} (seed 42)
  - results/benchmark_results.json
  - results/benchmark_summary.csv
  - results/trajectory_case_study.json (for detailed occlusion/non-linear trajectory plot)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ha_bytetrack import (
    BoTSORTLiteTracker,
    ByteTrackTracker,
    HAByteTrack,
    HAByteTrackConfig,
    OCSORTTracker,
    SORTTracker,
)
from eval.benchmark_suite import (
    BENCHMARK_SPECS,
    GeneratedSequence,
    export_sequence_mot_format,
    generate_sequence,
)
from eval.metrics import MOTMetrics, aggregate_mot_metrics, evaluate_mot_sequence


SEEDS = [42, 101, 202, 303, 404]


def build_trackers() -> Dict[str, Callable[[], object]]:
    return {
        "SORT": lambda: SORTTracker(det_thresh=0.50, iou_thresh=0.30, max_age=15, min_hits=2),
        "ByteTrack": lambda: ByteTrackTracker(
            track_high_thresh=0.50,
            track_low_thresh=0.10,
            new_track_thresh=0.60,
            track_buffer=30,
            match_thresh=0.80,
            second_match_thresh=0.50,
        ),
        "OC-SORT": lambda: OCSORTTracker(
            det_thresh=0.50,
            iou_thresh=0.30,
            max_age=30,
            min_hits=2,
            delta_t=3,
            inertia=0.20,
        ),
        "BoT-SORT-Lite": lambda: BoTSORTLiteTracker(
            track_high_thresh=0.50,
            track_low_thresh=0.10,
            new_track_thresh=0.60,
            track_buffer=30,
            match_thresh=0.80,
            second_match_thresh=0.50,
        ),
        "HA-ByteTrack": lambda: HAByteTrack(HAByteTrackConfig()),
    }


def run_tracker_on_sequence(
    tracker, seq: GeneratedSequence
) -> Tuple[Dict[int, np.ndarray], float]:
    """Run tracker across all frames of seq and return ({frame: [id, x1, y1, x2, y2, score]}, fps)."""
    pred_by_frame: Dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    for fid in range(1, seq.spec.num_frames + 1):
        dets = seq.det_by_frame.get(fid, np.empty((0, 5), dtype=np.float64))
        frame = seq.frames.get(fid) if seq.frames is not None else None
        tracks = tracker.update(dets, frame=frame)
        if tracks:
            rows = []
            for trk in tracks:
                b = trk.tlbr
                rows.append([trk.track_id, b[0], b[1], b[2], b[3], trk.score])
            pred_by_frame[fid] = np.asarray(rows, dtype=np.float64)
        else:
            pred_by_frame[fid] = np.empty((0, 6), dtype=np.float64)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    fps = seq.spec.num_frames / elapsed
    return pred_by_frame, fps


def main() -> None:
    out_data_dir = ROOT / "data" / "mot_stress_suite"
    out_res_dir = ROOT / "results"
    out_res_dir.mkdir(parents=True, exist_ok=True)

    tracker_factories = build_trackers()
    tracker_names = list(tracker_factories.keys())

    # Store per-(tracker, regime, seed) results
    raw_records: List[dict] = []
    by_tracker_regime: Dict[str, Dict[str, List[MOTMetrics]]] = {
        name: {spec.name: [] for spec in BENCHMARK_SPECS} for name in tracker_names
    }
    by_tracker_all: Dict[str, List[MOTMetrics]] = {name: [] for name in tracker_names}

    # Capture a detailed trajectory case study on seed=42 for S3_NonLinearMotion and S5_LowLightFlicker
    case_study: Dict[str, dict] = {}

    print(f"Running Multi-Regime MOT Benchmark ({len(BENCHMARK_SPECS)} regimes x {len(SEEDS)} seeds = {len(BENCHMARK_SPECS)*len(SEEDS)} sequences)...")
    for spec in BENCHMARK_SPECS:
        for seed in SEEDS:
            seq = generate_sequence(spec, seed=seed)
            if seed == 42:
                export_sequence_mot_format(seq, out_data_dir)

            for name in tracker_names:
                tracker = tracker_factories[name]()
                preds, fps = run_tracker_on_sequence(tracker, seq)
                m = evaluate_mot_sequence(seq.gt_by_frame, preds, fps=fps)
                by_tracker_regime[name][spec.name].append(m)
                by_tracker_all[name].append(m)

                rec = {
                    "tracker": name,
                    "regime": spec.name,
                    "seed": seed,
                    **m.to_dict(),
                }
                raw_records.append(rec)

                # Save detailed case study artifacts on seed 42
                if seed == 42 and spec.name in ("S2_HeavyOcclusion", "S3_NonLinearMotion", "S5_LowLightFlicker"):
                    if spec.name not in case_study:
                        case_study[spec.name] = {
                            "gt": {str(k): v.tolist() for k, v in seq.gt_by_frame.items()},
                            "det": {str(k): v.tolist() for k, v in seq.det_by_frame.items()},
                            "preds": {},
                        }
                    if name in ("ByteTrack", "OC-SORT", "HA-ByteTrack"):
                        case_study[spec.name]["preds"][name] = {
                            str(k): v.tolist() for k, v in preds.items()
                        }
                    if name == "HA-ByteTrack" and hasattr(tracker, "threshold_history"):
                        case_study[spec.name]["oadt_thresholds"] = [
                            float(x) for x in tracker.threshold_history
                        ]

        print(f"  Completed {spec.name} across {len(SEEDS)} seeds.")

    # Compute per-regime means/stds and overall summary
    regime_summary: Dict[str, Dict[str, dict]] = {}
    for spec in BENCHMARK_SPECS:
        regime_summary[spec.name] = {}
        for name in tracker_names:
            ms = by_tracker_regime[name][spec.name]
            agg = aggregate_mot_metrics(ms)
            regime_summary[spec.name][name] = {
                **agg.to_dict(),
                "HOTA_std": float(np.std([x.HOTA for x in ms], ddof=1)),
                "MOTA_std": float(np.std([x.MOTA for x in ms], ddof=1)),
                "IDF1_std": float(np.std([x.IDF1 for x in ms], ddof=1)),
                "AssA_std": float(np.std([x.AssA for x in ms], ddof=1)),
                "IDSW_mean": float(np.mean([x.IDSW for x in ms])),
                "Frag_mean": float(np.mean([x.Frag for x in ms])),
            }

    overall_summary: Dict[str, dict] = {}
    for name in tracker_names:
        ms = by_tracker_all[name]
        agg = aggregate_mot_metrics(ms)
        # Also compute average across the 5 seed-level macro averages for clean std reporting
        seed_hotas, seed_motas, seed_idf1s, seed_assas = [], [], [], []
        for s_idx in range(len(SEEDS)):
            sub = [by_tracker_regime[name][sp.name][s_idx] for sp in BENCHMARK_SPECS]
            s_agg = aggregate_mot_metrics(sub)
            seed_hotas.append(s_agg.HOTA)
            seed_motas.append(s_agg.MOTA)
            seed_idf1s.append(s_agg.IDF1)
            seed_assas.append(s_agg.AssA)

        overall_summary[name] = {
            **agg.to_dict(),
            "HOTA_seed_std": float(np.std(seed_hotas, ddof=1)),
            "MOTA_seed_std": float(np.std(seed_motas, ddof=1)),
            "IDF1_seed_std": float(np.std(seed_idf1s, ddof=1)),
            "AssA_seed_std": float(np.std(seed_assas, ddof=1)),
            "IDSW_per_suite": float(agg.IDSW / len(SEEDS)),
            "Frag_per_suite": float(agg.Frag / len(SEEDS)),
        }

    # Paired statistical significance tests across all 30 (regime, seed) runs
    significance: Dict[str, dict] = {}
    ha_hota = np.array([m.HOTA for m in by_tracker_all["HA-ByteTrack"]])
    ha_idf1 = np.array([m.IDF1 for m in by_tracker_all["HA-ByteTrack"]])
    ha_mota = np.array([m.MOTA for m in by_tracker_all["HA-ByteTrack"]])
    ha_idsw = np.array([m.IDSW for m in by_tracker_all["HA-ByteTrack"]], dtype=float)

    for baseline in ["SORT", "ByteTrack", "OC-SORT", "BoT-SORT-Lite"]:
        b_hota = np.array([m.HOTA for m in by_tracker_all[baseline]])
        b_idf1 = np.array([m.IDF1 for m in by_tracker_all[baseline]])
        b_mota = np.array([m.MOTA for m in by_tracker_all[baseline]])
        b_idsw = np.array([m.IDSW for m in by_tracker_all[baseline]], dtype=float)

        t_hota, p_hota_t = stats.ttest_rel(ha_hota, b_hota)
        w_hota, p_hota_w = stats.wilcoxon(ha_hota - b_hota)
        t_idf1, p_idf1_t = stats.ttest_rel(ha_idf1, b_idf1)
        w_idf1, p_idf1_w = stats.wilcoxon(ha_idf1 - b_idf1)
        t_mota, p_mota_t = stats.ttest_rel(ha_mota, b_mota)

        significance[f"HA-ByteTrack_vs_{baseline}"] = {
            "n_pairs": int(len(ha_hota)),
            "delta_HOTA": float(np.mean(ha_hota - b_hota)),
            "delta_IDF1": float(np.mean(ha_idf1 - b_idf1)),
            "delta_MOTA": float(np.mean(ha_mota - b_mota)),
            "delta_IDSW_mean": float(np.mean(ha_idsw - b_idsw)),
            "HOTA_paired_t": float(t_hota),
            "HOTA_paired_p": float(p_hota_t),
            "HOTA_wilcoxon_p": float(p_hota_w),
            "IDF1_paired_t": float(t_idf1),
            "IDF1_paired_p": float(p_idf1_t),
            "IDF1_wilcoxon_p": float(p_idf1_w),
            "MOTA_paired_t": float(t_mota),
            "MOTA_paired_p": float(p_mota_t),
        }

    payload = {
        "seeds": SEEDS,
        "regimes": [sp.name for sp in BENCHMARK_SPECS],
        "overall": overall_summary,
        "by_regime": regime_summary,
        "significance": significance,
        "raw": raw_records,
    }
    (out_res_dir / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (out_res_dir / "trajectory_case_study.json").write_text(
        json.dumps(case_study), encoding="utf-8"
    )

    # Save tidy CSV summary
    rows_csv = []
    for name in tracker_names:
        o = overall_summary[name]
        rows_csv.append(
            {
                "Tracker": name,
                "HOTA": round(o["HOTA"], 2),
                "DetA": round(o["DetA"], 2),
                "AssA": round(o["AssA"], 2),
                "MOTA": round(o["MOTA"], 2),
                "IDF1": round(o["IDF1"], 2),
                "IDSW_total_30seq": o["IDSW"],
                "IDSW_per_suite": round(o["IDSW_per_suite"], 1),
                "Frag_per_suite": round(o["Frag_per_suite"], 1),
                "FPS": round(o["FPS"], 1),
            }
        )
    df = pd.DataFrame(rows_csv)
    df.to_csv(out_res_dir / "benchmark_summary.csv", index=False)

    print("\n=== OVERALL MULTI-REGIME BENCHMARK SUMMARY (Mean over 6 regimes x 5 seeds) ===")
    print(df.to_string(index=False))

    print("\n=== PER-REGIME HOTA (%) ===")
    r_rows = []
    for sp in BENCHMARK_SPECS:
        row = {"Regime": sp.name}
        for name in tracker_names:
            row[name] = round(regime_summary[sp.name][name]["HOTA"], 2)
        r_rows.append(row)
    print(pd.DataFrame(r_rows).to_string(index=False))

    print("\n=== PER-REGIME IDF1 (%) ===")
    i_rows = []
    for sp in BENCHMARK_SPECS:
        row = {"Regime": sp.name}
        for name in tracker_names:
            row[name] = round(regime_summary[sp.name][name]["IDF1"], 2)
        i_rows.append(row)
    print(pd.DataFrame(i_rows).to_string(index=False))


if __name__ == "__main__":
    main()
