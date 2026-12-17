"""Automated All-Around Tracker Calibration & Parameter Optimization.

Optimizes HA-ByteTrack's association, adaptive filtering, and occlusion-recovery
parameters across all six diverse tracking regimes (linear crowd, heavy occlusion,
non-linear motion, moving camera, low-light flicker, and combined extreme) via
coordinate-ascent search, saving the learned profile to:
    data/learned_tracker_config.json

Run:
    python scripts/tune_tracker.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ha_bytetrack import HAByteTrack, HAByteTrackConfig
from eval.benchmark_suite import BENCHMARK_SPECS, generate_sequence
from eval.metrics import aggregate_mot_metrics, evaluate_mot_sequence
from scripts.run_benchmarks import run_tracker_on_sequence

OUT_JSON = ROOT / "data" / "learned_tracker_config.json"


def objective_score(agg) -> float:
    """Composite all-around MOT objective balancing HOTA, IDF1, MOTA, and low IDSW."""
    return 0.55 * agg.HOTA + 0.30 * agg.IDF1 + 0.15 * agg.MOTA - 0.03 * agg.IDSW


def eval_params(params: Dict[str, Any], seqs: list) -> Tuple[float, dict]:
    cfg = HAByteTrackConfig(**params)
    metrics = []
    for s in seqs:
        preds, fps = run_tracker_on_sequence(HAByteTrack(cfg), s)
        metrics.append(evaluate_mot_sequence(s.gt_by_frame, preds, fps=fps))
    agg = aggregate_mot_metrics(metrics)
    return objective_score(agg), {
        "HOTA": round(agg.HOTA, 3),
        "AssA": round(agg.AssA, 3),
        "DetA": round(agg.DetA, 3),
        "MOTA": round(agg.MOTA, 3),
        "IDF1": round(agg.IDF1, 3),
        "IDSW": int(agg.IDSW),
        "FPS": round(agg.FPS, 1),
    }


def main() -> None:
    print("Preparing all-around 6-regime calibration benchmark...")
    # Shorten frames slightly to 200 during search for fast iteration while preserving all dynamics
    cal_seqs = []
    for sp in BENCHMARK_SPECS:
        short_sp = type(sp)(**{**sp.__dict__, "num_frames": 200})
        cal_seqs.append(generate_sequence(short_sp, seed=42))

    best_params: Dict[str, Any] = {
        "nsa_beta_min": 0.20,
        "nsa_alpha": 5.2,
        "nsa_gamma": 1.5,
        "oadt_scene_gain": 0.70,
        "oadt_occ_gain": 0.25,
        "ocm_weight": 0.10,
        "diou_weight": 0.05,
        "scale_weight": 0.06,
        "match_thresh": 0.85,
        "second_match_thresh": 0.55,
        "ocr_thresh": 0.75,
    }

    t0 = time.perf_counter()
    best_obj, best_metrics = eval_params(best_params, cal_seqs)
    init_metrics = dict(best_metrics)
    print(f"Initial Baseline | Obj={best_obj:.3f} | {best_metrics}")

    search_grid: List[Tuple[str, List[float]]] = [
        ("nsa_alpha", [4.0, 5.2, 6.2, 7.2]),
        ("nsa_beta_min", [0.15, 0.20, 0.28]),
        ("ocm_weight", [0.06, 0.10, 0.16]),
        ("oadt_scene_gain", [0.55, 0.70, 0.85]),
        ("diou_weight", [0.03, 0.05, 0.10]),
        ("match_thresh", [0.82, 0.85, 0.88]),
        ("second_match_thresh", [0.50, 0.55, 0.62]),
        ("ocr_thresh", [0.70, 0.75, 0.82]),
    ]

    history = [{"step": "initial", "obj": round(best_obj, 4), "metrics": best_metrics}]

    for param_name, candidates in search_grid:
        local_best_val = best_params[param_name]
        for val in candidates:
            if abs(val - best_params[param_name]) < 1e-9:
                continue
            trial = dict(best_params)
            trial[param_name] = val
            obj, m = eval_params(trial, cal_seqs)
            if obj > best_obj + 1e-4:
                best_obj = obj
                best_metrics = m
                local_best_val = val
                print(f"  [Improved] {param_name}={val} -> Obj={best_obj:.3f} | {best_metrics}")
        best_params[param_name] = local_best_val
        history.append(
            {
                "step": param_name,
                "chosen": local_best_val,
                "obj": round(best_obj, 4),
                "metrics": best_metrics,
            }
        )

    # Final validation on full 300-frame unseen seed (seed=101)
    print("\nValidating learned parameters on unseen full 300-frame sequences (seed=101)...")
    val_seqs = [generate_sequence(sp, seed=101) for sp in BENCHMARK_SPECS]
    _, val_before = eval_params({}, val_seqs)
    _, val_after = eval_params(best_params, val_seqs)

    payload = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "learned_params": best_params,
        "calibration_before": init_metrics,
        "calibration_after": best_metrics,
        "unseen_val_before": val_before,
        "unseen_val_after": val_after,
        "history": history,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== ALL-AROUND TRACKER CALIBRATION COMPLETE ===")
    print("Unseen Val Before:", val_before)
    print("Unseen Val After :", val_after)
    print(f"Saved learned tracker parameters -> {OUT_JSON}")


if __name__ == "__main__":
    main()
