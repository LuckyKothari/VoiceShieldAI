"""Evaluation Metrics for Deepfake & Spoofing Detection Systems.

Computes:
- Equal Error Rate (EER) and operating threshold
- Receiver Operating Characteristic Area Under Curve (ROC-AUC)
- Brier Calibration Score
- Expected Calibration Error (ECE)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and the corresponding decision threshold.

    Returns:
        Tuple of (eer_percentage, eer_threshold).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr

    # Find the index where FPR and FNR intersect
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    threshold = thresholds[idx]

    return round(float(eer * 100.0), 3), round(float(threshold), 4)


def compute_expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across probability confidence bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (y_score >= bin_lower) & (y_score < bin_upper if i < n_bins - 1 else y_score <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_score[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return round(float(ece * 100.0), 3)


def compute_comprehensive_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute complete benchmark evaluation metrics."""
    eer, threshold = compute_eer(y_true, y_score)
    auc = round(float(roc_auc_score(y_true, y_score) * 100.0), 3)
    brier = round(float(np.mean((y_score - y_true) ** 2)), 4)
    ece = compute_expected_calibration_error(y_true, y_score)

    preds_50 = (y_score >= 0.5).astype(int)
    acc = round(float(np.mean(preds_50 == y_true) * 100.0), 3)

    return {
        "accuracy_pct": acc,
        "roc_auc_pct": auc,
        "eer_pct": eer,
        "eer_threshold": threshold,
        "brier_score": brier,
        "ece_pct": ece,
    }
