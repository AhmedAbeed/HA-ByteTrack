"""Systematic Ablation Study & Hyperparameter Sensitivity Analysis.

Evaluates:
  1. Incremental Build-up Ablation (from canonical ByteTrack -> Full HA-ByteTrack)
  2. Leave-One-Out Component Ablation (removing each module from HA-ByteTrack)
  3. Hyperparameter Sensitivity Sweeps:
       - NSA-KF noise amplification alpha
       - OCM angular velocity weight lambda_v
       - OADT scene adaptation gain kappa_s

Saves results to:
  - results/ablation_results.json
  - results/ablation_summary.csv
  - results/sensitivity_results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ha_bytetrack import HAByteTrack, HAByteTrackConfig
from eval.benchmark_suite import BENCHMARK_SPECS, generate_sequence
from eval.metrics import aggregate_mot_metrics, evaluate_mot_sequence
from scripts.run_benchmarks import run_tracker_on_sequence


ABLATION_SEEDS = [42, 101, 202]


def evaluate_config_across_suite(
    cfg: HAByteTrackConfig, sequences_cache: List
) -> dict:
    metrics_all = []
    by_regime: Dict[str, List] = {sp.name: [] for sp in BENCHMARK_SPECS}
    for seq in sequences_cache:
        tracker = HAByteTrack(cfg)
        preds, fps = run_tracker_on_sequence(tracker, seq)
        m = evaluate_mot_sequence(seq.gt_by_frame, preds, fps=fps)
        metrics_all.append(m)
        by_regime[seq.spec.name].append(m)

    agg = aggregate_mot_metrics(metrics_all)
    per_reg = {
        r: {
            "HOTA": aggregate_mot_metrics(ms).HOTA,
            "MOTA": aggregate_mot_metrics(ms).MOTA,
            "IDF1": aggregate_mot_metrics(ms).IDF1,
            "AssA": aggregate_mot_metrics(ms).AssA,
            "IDSW": aggregate_mot_metrics(ms).IDSW,
        }
        for r, ms in by_regime.items()
    }
    return {
        **agg.to_dict(),
        "IDSW_per_suite": float(agg.IDSW / len(ABLATION_SEEDS)),
        "Frag_per_suite": float(agg.Frag / len(ABLATION_SEEDS)),
        "by_regime": per_reg,
    }


def main() -> None:
    out_res = ROOT / "results"
    out_res.mkdir(parents=True, exist_ok=True)

    print(f"Pre-generating {len(BENCHMARK_SPECS) * len(ABLATION_SEEDS)} benchmark sequences for ablations...")
    seq_cache = []
    for sp in BENCHMARK_SPECS:
        for seed in ABLATION_SEEDS:
            seq_cache.append(generate_sequence(sp, seed=seed))

    # 1) Incremental build-up configurations
    incremental_configs: List[Tuple[str, HAByteTrackConfig]] = [
        (
            "V0: ByteTrack (Base)",
            HAByteTrackConfig(
                match_thresh=0.80,
                second_match_thresh=0.50,
                use_nsa_kf=False,
                use_diou=False,
                use_ocm=False,
                use_oru=False,
                use_ocr=False,
                use_oadt=False,
                use_cmc=False,
            ),
        ),
        (
            "V1: + NSA-KF",
            HAByteTrackConfig(
                match_thresh=0.80,
                second_match_thresh=0.50,
                use_nsa_kf=True,
                use_diou=False,
                use_ocm=False,
                use_oru=False,
                use_ocr=False,
                use_oadt=False,
                use_cmc=False,
            ),
        ),
        (
            "V2: + NSA-KF + DIoU",
            HAByteTrackConfig(
                use_nsa_kf=True,
                use_diou=True,
                use_ocm=False,
                use_oru=False,
                use_ocr=False,
                use_oadt=False,
                use_cmc=False,
            ),
        ),
        (
            "V3: + OCM/OCR/ORU",
            HAByteTrackConfig(
                use_nsa_kf=True,
                use_diou=True,
                use_ocm=True,
                use_oru=True,
                use_ocr=True,
                use_oadt=False,
                use_cmc=False,
            ),
        ),
        (
            "V4: + OADT",
            HAByteTrackConfig(
                use_nsa_kf=True,
                use_diou=True,
                use_ocm=True,
                use_oru=True,
                use_ocr=True,
                use_oadt=True,
                use_cmc=False,
            ),
        ),
        (
            "V5: HA-ByteTrack (Full + CMC)",
            HAByteTrackConfig(),
        ),
    ]

    # 2) Leave-one-out ablations (removing one component at a time from Full HA-ByteTrack)
    loo_configs: List[Tuple[str, HAByteTrackConfig]] = [
        ("Full HA-ByteTrack", HAByteTrackConfig()),
        ("w/o NSA-KF", HAByteTrackConfig(use_nsa_kf=False)),
        ("w/o DIoU", HAByteTrackConfig(use_diou=False)),
        ("w/o OCM+OCR+ORU", HAByteTrackConfig(use_ocm=False, use_ocr=False, use_oru=False)),
        ("w/o OADT", HAByteTrackConfig(use_oadt=False)),
        ("w/o CMC", HAByteTrackConfig(use_cmc=False)),
    ]

    print("Running Incremental Ablation Study...")
    inc_results = {}
    for label, cfg in incremental_configs:
        res = evaluate_config_across_suite(cfg, seq_cache)
        inc_results[label] = res
        print(
            f"  {label:30s} | HOTA={res['HOTA']:.2f}  AssA={res['AssA']:.2f}  "
            f"MOTA={res['MOTA']:.2f}  IDF1={res['IDF1']:.2f}  IDSW/suite={res['IDSW_per_suite']:.1f}  FPS={res['FPS']:.1f}"
        )

    print("\nRunning Leave-One-Out Ablation Study...")
    loo_results = {}
    for label, cfg in loo_configs:
        res = evaluate_config_across_suite(cfg, seq_cache)
        loo_results[label] = res
        print(
            f"  {label:30s} | HOTA={res['HOTA']:.2f}  AssA={res['AssA']:.2f}  "
            f"MOTA={res['MOTA']:.2f}  IDF1={res['IDF1']:.2f}  IDSW/suite={res['IDSW_per_suite']:.1f}"
        )

    ablation_payload = {
        "seeds": ABLATION_SEEDS,
        "incremental": inc_results,
        "leave_one_out": loo_results,
    }
    (out_res / "ablation_results.json").write_text(
        json.dumps(ablation_payload, indent=2), encoding="utf-8"
    )

    csv_rows = []
    for label, res in inc_results.items():
        csv_rows.append(
            {
                "Variant": label,
                "HOTA": round(res["HOTA"], 2),
                "DetA": round(res["DetA"], 2),
                "AssA": round(res["AssA"], 2),
                "MOTA": round(res["MOTA"], 2),
                "IDF1": round(res["IDF1"], 2),
                "IDSW_per_suite": round(res["IDSW_per_suite"], 1),
                "FPS": round(res["FPS"], 1),
            }
        )
    pd.DataFrame(csv_rows).to_csv(out_res / "ablation_summary.csv", index=False)

    # 3) Hyperparameter sensitivity sweeps (using seed 42 across all 6 regimes for crisp curves)
    print("\nRunning Hyperparameter Sensitivity Sweeps...")
    sens_cache = [generate_sequence(sp, seed=42) for sp in BENCHMARK_SPECS]

    sweeps = {
        "nsa_alpha": [0.0, 1.0, 2.0, 3.0, 4.5, 6.0],
        "ocm_weight": [0.0, 0.05, 0.10, 0.20, 0.35, 0.50],
        "oadt_scene_gain": [0.0, 0.15, 0.30, 0.45, 0.60, 0.80],
        "diou_weight": [0.0, 0.10, 0.20, 0.35, 0.50, 0.70],
    }
    sens_results: Dict[str, List[dict]] = {}
    for param, values in sweeps.items():
        sens_results[param] = []
        for val in values:
            cfg = HAByteTrackConfig(**{param: val})
            ms = []
            for seq in sens_cache:
                trk = HAByteTrack(cfg)
                preds, fps = run_tracker_on_sequence(trk, seq)
                ms.append(evaluate_mot_sequence(seq.gt_by_frame, preds, fps=fps))
            agg = aggregate_mot_metrics(ms)
            sens_results[param].append(
                {
                    "value": val,
                    "HOTA": agg.HOTA,
                    "MOTA": agg.MOTA,
                    "IDF1": agg.IDF1,
                    "AssA": agg.AssA,
                    "IDSW": agg.IDSW,
                }
            )
        print(f"  Completed sweep for {param}: {[round(r['HOTA'], 2) for r in sens_results[param]]}")

    (out_res / "sensitivity_results.json").write_text(
        json.dumps(sens_results, indent=2), encoding="utf-8"
    )
    print("Ablation & sensitivity studies saved successfully.")


if __name__ == "__main__":
    main()
