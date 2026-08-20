"""Anti-Spoofing Performance Metrics: EER, FAR, FRR, AUC-ROC, and min t-DCF."""

import numpy as np
from pydantic import BaseModel, Field
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score, roc_curve


class EvaluationReport(BaseModel):
    """Encapsulates biometric verification and anti-spoofing performance metrics."""

    eer: float = Field(..., description="Equal Error Rate in percentage (%)")
    optimal_threshold: float = Field(..., description="Decision threshold where FAR equals FRR")
    auc_roc: float = Field(..., description="Area Under ROC Curve (0.0 to 1.0)")
    far_at_eer: float = Field(..., description="False Acceptance Rate at EER (%)")
    frr_at_eer: float = Field(..., description="False Rejection Rate at EER (%)")
    min_tdcf: float = Field(..., description="Minimum Tandem Detection Cost Function")
    num_human_samples: int
    num_synthetic_samples: int


def compute_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute False Rejection Rate (FRR), False Acceptance Rate (FAR), and thresholds.

    Args:
        labels: Ground truth binary array (0 = Human/Bona-fide, 1 = Synthetic/Spoof).
        scores: Predicted synthetic probability scores in [0.0, 1.0].

    Returns:
        Tuple of (fpr, fnr, thresholds).
    """
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    return fpr, fnr, thresholds


def compute_eer(
    labels: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Calculate the Equal Error Rate (EER) and optimal threshold.

    Returns:
        Tuple of (eer_pct, optimal_threshold, auc_roc, far_at_eer_pct, frr_at_eer_pct).
    """
    if len(np.unique(labels)) < 2:
        raise ValueError("Evaluation requires at least two distinct classes (0=Human, 1=Synthetic).")

    fpr, fnr, thresholds = compute_roc_curve(labels, scores)
    auc = float(roc_auc_score(labels, scores))

    # Corner cases
    if np.all(fpr == fnr):
        eer = float(fpr[0])
        return round(eer * 100.0, 2), float(thresholds[0]), round(auc, 4), round(eer * 100.0, 2), round(eer * 100.0, 2)

    # Find the threshold where FAR equals FRR using linear interpolation
    try:
        tpr = 1.0 - fnr
        interp_tpr = interp1d(fpr, tpr)
        eer = float(brentq(lambda x: 1.0 - x - interp_tpr(x), 0.0, 1.0))
        # Find threshold corresponding to EER
        threshold_interp = interp1d(fpr, thresholds, bounds_error=False, fill_value=(thresholds[0], thresholds[-1]))
        optimal_thresh = float(threshold_interp(eer))
    except Exception:
        # Fallback to closest point
        diff = np.abs(fnr - fpr)
        idx = np.argmin(diff)
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        optimal_thresh = float(thresholds[idx])

    eer_pct = round(eer * 100.0, 2)
    return eer_pct, round(optimal_thresh, 4), round(auc, 4), eer_pct, eer_pct


def compute_min_tdcf(
    labels: np.ndarray,
    scores: np.ndarray,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> float:
    """Compute normalized minimum Detection Cost Function (min t-DCF)."""
    fpr, fnr, _ = compute_roc_curve(labels, scores)
    # Detection cost = C_miss * P_target * FNR + C_fa * (1 - P_target) * FPR
    cost = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    default_cost = min(c_miss * p_target, c_fa * (1.0 - p_target))
    min_cost = float(np.min(cost) / default_cost)
    return round(min_cost, 4)


def evaluate_anti_spoofing(
    labels: np.ndarray,
    scores: np.ndarray,
) -> EvaluationReport:
    """Produce comprehensive anti-spoofing evaluation report."""
    eer, opt_thresh, auc, far, frr = compute_eer(labels, scores)
    min_tdcf = compute_min_tdcf(labels, scores)

    num_human = int(np.sum(labels == 0))
    num_synth = int(np.sum(labels == 1))

    return EvaluationReport(
        eer=eer,
        optimal_threshold=opt_thresh,
        auc_roc=auc,
        far_at_eer=far,
        frr_at_eer=frr,
        min_tdcf=min_tdcf,
        num_human_samples=num_human,
        num_synthetic_samples=num_synth,
    )
