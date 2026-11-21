"""Tie-aware risk/coverage and empirical K=1 fallback evaluation on dev."""
import json
from pathlib import Path
import numpy as np


def load_failure_threshold(path=Path("configs/failure_threshold.json")):
    config = json.loads(Path(path).read_text())
    value = config["threshold_m"]
    if (config.get("status") != "frozen"
            or config.get("metric") != "planar_ADE_6.4s_m"
            or config.get("comparison") != "strictly_greater_than"
            or type(value) not in (int, float) or not np.isfinite(value) or value < 0):
        raise ValueError("Expected a frozen finite ADE@6.4s threshold with strict comparison")
    return float(value)


def risk_coverage(confidence, selected_errors, baseline_errors, failure_threshold):
    q, selected, baseline = [np.asarray(v, dtype=float)
                             for v in (confidence, selected_errors, baseline_errors)]
    if (q.ndim != 1 or not len(q) or selected.shape != q.shape or baseline.shape != q.shape
            or not all(np.isfinite(v).all() for v in (q, selected, baseline))
            or np.any((q < 0) | (q > 1)) or np.any(selected < 0) or np.any(baseline < 0)
            or not np.isfinite(failure_threshold) or failure_threshold < 0):
        raise ValueError('Expected aligned finite confidence/errors and a nonnegative threshold')
    curve = []
    # Include whole tied-confidence groups so row order cannot improve coverage.
    for threshold in [None, *sorted(set(q.tolist()), reverse=True)]:
        keep = np.zeros(len(q), dtype=bool) if threshold is None else q >= threshold
        fallback = np.where(keep, selected, baseline)
        curve.append(dict(confidence_threshold=threshold, retained_clips=int(keep.sum()),
            coverage=float(keep.mean()),
            selected_failure_risk=float(np.mean(selected[keep] > failure_threshold)) if keep.any() else None,
            selected_mean_ade_m=float(selected[keep].mean()) if keep.any() else None,
            fallback_failure_rate=float(np.mean(fallback > failure_threshold)),
            fallback_mean_ade_m=float(fallback.mean())))
    return dict(failure_threshold_m=float(failure_threshold), failure_rule='ADE strictly greater than threshold',
        baseline_failure_rate=float(np.mean(baseline > failure_threshold)), curve=curve,
        note='Dev diagnostic. No operating confidence threshold or safety guarantee is established.')
