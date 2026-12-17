"""Generate benchmark, ablation, sensitivity, and diagnostic charts in results/plots/."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
PLOT_DIR = RES_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "SORT": "#8C96A0",
    "ByteTrack": "#3B7DD8",
    "OC-SORT": "#E68A2E",
    "BoT-SORT-Lite": "#2CA089",
    "HA-ByteTrack": "#C92A42",
}

REGIME_SHORT = {
    "S1_LinearCrowd": "S1: Linear\nCrowd",
    "S2_HeavyOcclusion": "S2: Heavy\nOcclusion",
    "S3_NonLinearMotion": "S3: Non-Linear\nMotion",
    "S4_MovingCamera": "S4: Moving\nCamera",
    "S5_LowLightFlicker": "S5: Low-Light\nFlicker",
    "S6_CombinedExtreme": "S6: Combined\nExtreme",
}


def save_plot(fig: plt.Figure, name: str) -> None:
    fig.savefig(PLOT_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_regime_comparison(bench: dict) -> None:
    regimes = bench["regimes"]
    trackers = ["SORT", "ByteTrack", "OC-SORT", "BoT-SORT-Lite", "HA-ByteTrack"]
    x = np.arange(len(regimes))
    width = 0.155

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    for ax, metric, title in [
        (axes[0], "HOTA", "Higher Order Tracking Accuracy (HOTA %)"),
        (axes[1], "IDF1", "Identity F1 Score (IDF1 %)"),
    ]:
        for idx, trk in enumerate(trackers):
            vals = [bench["by_regime"][r][trk][metric] for r in regimes]
            stds = [bench["by_regime"][r][trk][f"{metric}_std"] for r in regimes]
            bars = ax.bar(
                x + (idx - 2) * width,
                vals,
                width=width * 0.94,
                label=trk,
                color=COLORS[trk],
                edgecolor="white",
                linewidth=0.5,
                yerr=stds,
                capsize=2.0,
                error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
                zorder=3,
            )
            if trk == "HA-ByteTrack":
                for b, v, s in zip(bars, vals, stds):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + s + 1.0,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color="#9F1239",
                    )
        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([REGIME_SHORT[r] for r in regimes])
        ax.set_ylabel(f"{metric} (%)")
        ymin = max(0, min(bench["by_regime"][r][t][metric] for r in regimes for t in trackers) - 8)
        ax.set_ylim(ymin, 105)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_plot(fig, "fig2_regime_comparison")


def plot_ablation_and_pareto(bench: dict, ablat: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    ax = axes[0]
    inc = ablat["incremental"]
    labels = list(inc.keys())
    short = ["V0:\nByteTrack", "V1:\n+NSA-KF", "V2:\n+DIoU", "V3:\n+OCM/ORU", "V4:\n+OADT", "V5:\nFull (+CMC)"]
    hotas = [inc[k]["HOTA"] for k in labels]
    idf1s = [inc[k]["IDF1"] for k in labels]
    assas = [inc[k]["AssA"] for k in labels]
    x = np.arange(len(labels))

    ax.plot(x, hotas, marker="o", linewidth=2.2, color="#C92A42", label="HOTA (%)")
    ax.plot(x, idf1s, marker="s", linewidth=2.0, color="#3B7DD8", label="IDF1 (%)")
    ax.plot(x, assas, marker="^", linewidth=2.0, color="#2CA089", linestyle="--", label="AssA (%)")
    for i, (h, f) in enumerate(zip(hotas, idf1s)):
        ax.annotate(f"{h:.2f}", (i, h), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, fontweight="bold", color="#9F1239")
        ax.annotate(f"{f:.2f}", (i, f), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.2, color="#1D4ED8")
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Score (%)")
    ax.set_title("Incremental Component Ablation")
    ax.set_ylim(min(assas) - 4, max(idf1s) + 4.5)
    ax.legend(loc="lower right", frameon=True)

    ax2 = axes[1]
    offsets = {
        "HA-ByteTrack": (10, -4, "left"),
        "BoT-SORT-Lite": (-10, 8, "right"),
        "ByteTrack": (10, 4, "left"),
        "OC-SORT": (-10, -10, "right"),
        "SORT": (-10, 6, "right"),
    }
    for name in ["SORT", "ByteTrack", "OC-SORT", "BoT-SORT-Lite", "HA-ByteTrack"]:
        o = bench["overall"][name]
        fps, hota, idf1 = o["FPS"], o["HOTA"], o["IDF1"]
        is_ha = name == "HA-ByteTrack"
        ax2.scatter(
            fps, hota, s=220 if is_ha else 95, color=COLORS[name],
            marker="*" if is_ha else "o", edgecolors="#1E293B", linewidths=0.9,
            zorder=5, label=f"{name} (IDF1={idf1:.1f}%)",
        )
        dx, dy, ha = offsets[name]
        ax2.annotate(
            f"{name}\n({hota:.1f}%, {fps:.0f} FPS)", (fps, hota),
            textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.6,
            fontweight="bold" if is_ha else "normal",
            color="#9F1239" if is_ha else "#1E293B",
        )
    ax2.axvline(30.0, color="#64748B", linestyle=":", linewidth=1.3, label="Real-Time (30 FPS)")
    ax2.set_xscale("log")
    ax2.set_xlim(25, 850)
    ax2.set_ylim(61.5, 75.8)
    ax2.set_xlabel("Tracker Throughput on CPU (FPS, log scale)")
    ax2.set_ylabel("Macro-Average HOTA (%)")
    ax2.set_title("Accuracy vs. CPU Speed Trade-off")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True)

    fig.tight_layout()
    save_plot(fig, "fig3_ablation_and_pareto")


def plot_sensitivity(sens: dict) -> None:
    specs = [
        ("nsa_alpha", r"NSA-KF Noise Amplification ($\alpha$)", 3.0),
        ("ocm_weight", r"OCM Angular Weight ($\lambda_v$)", 0.20),
        ("oadt_scene_gain", r"OADT Scene Gain ($\kappa_s$)", 0.45),
        ("diou_weight", r"DIoU Distance Weight ($w_d$)", 0.20),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2))
    for ax, (key, xlabel, default_val) in zip(axes.flat, specs):
        rows = sens[key]
        xs = [r["value"] for r in rows]
        hotas = [r["HOTA"] for r in rows]
        idf1s = [r["IDF1"] for r in rows]
        ax.plot(xs, hotas, marker="o", linewidth=2.0, color="#C92A42", label="HOTA (%)")
        ax.plot(xs, idf1s, marker="s", linewidth=1.8, color="#3B7DD8", linestyle="--", label="IDF1 (%)")
        ax.axvline(default_val, color="#0F766E", linestyle=":", linewidth=1.4, label=f"Default ({default_val})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Score (%)")
        ax.legend(loc="best", fontsize=7.6, frameon=True)
    fig.suptitle("Hyperparameter Sensitivity Across All 6 MOT Regimes", fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_plot(fig, "fig4_sensitivity_curves")


def main() -> None:
    bench = json.loads((RES_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    ablat = json.loads((RES_DIR / "ablation_results.json").read_text(encoding="utf-8"))
    sens = json.loads((RES_DIR / "sensitivity_results.json").read_text(encoding="utf-8"))
    plot_regime_comparison(bench)
    plot_ablation_and_pareto(bench, ablat)
    plot_sensitivity(sens)
    print(f"Saved updated result plots in {PLOT_DIR}")


if __name__ == "__main__":
    main()
