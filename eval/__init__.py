"""MOT evaluation metrics and multi-regime benchmark suite."""

from .metrics import evaluate_mot_sequence, aggregate_mot_metrics, MOTMetrics

__all__ = ["evaluate_mot_sequence", "aggregate_mot_metrics", "MOTMetrics"]
