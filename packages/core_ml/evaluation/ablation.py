"""Feature Group Ablation & Contribution Analyzer for Voice Anti-Spoofing.

Analyzes the relative discriminative power and redundancy of acoustic sub-groups:
- Group 1: Pitch & F0 Jitter / Prosody Dynamics (indices 0..4, 5 dims)
- Group 2: High-Frequency Energy & Spectral Descriptors (indices 5..29, 25 dims)
- Group 3: Linear Frequency Cepstral Coefficients LFCC (indices 30..109, 80 dims)
- Group 4: Log-Mel Spectrogram Statistics (indices 110..173, 64 dims)
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from packages.core_ml.evaluation.metrics import compute_eer

FEATURE_GROUPS = {
    "pitch_dynamics": (0, 5),
    "spectral_descriptors_hf": (5, 30),
    "linear_lfcc": (30, 110),
    "log_mel_spectrogram": (110, 174),
}


def run_feature_ablation_study(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Train on individual feature groups and ablated subsets to measure EER contribution."""
    results: dict[str, dict[str, float]] = {}

    # 1. Full 174-D Baseline
    clf_full = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=42)
    clf_full.fit(X_train, y_train)
    p_full = clf_full.predict_proba(X_val)[:, 1]
    eer_full, _ = compute_eer(y_val, p_full)
    auc_full = roc_auc_score(y_val, p_full) * 100.0

    results["FULL_174D_ENSEMBLE"] = {"eer_pct": eer_full, "roc_auc_pct": round(auc_full, 2)}

    # 2. Standalone Group Performance (How well each group performs ALONE)
    for group_name, (start_idx, end_idx) in FEATURE_GROUPS.items():
        X_tr_grp = X_train[:, start_idx:end_idx]
        X_val_grp = X_val[:, start_idx:end_idx]

        clf_grp = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=42)
        clf_grp.fit(X_tr_grp, y_train)
        p_grp = clf_grp.predict_proba(X_val_grp)[:, 1]
        eer_grp, _ = compute_eer(y_val, p_grp)
        auc_grp = roc_auc_score(y_val, p_grp) * 100.0

        results[f"STANDALONE_{group_name.upper()}"] = {
            "num_features": end_idx - start_idx,
            "eer_pct": eer_grp,
            "roc_auc_pct": round(auc_grp, 2),
        }

    # 3. Leave-One-Group-Out Ablation (How much performance drops when removing a group)
    for group_name, (start_idx, end_idx) in FEATURE_GROUPS.items():
        mask = np.ones(X_train.shape[1], dtype=bool)
        mask[start_idx:end_idx] = False

        X_tr_ablated = X_train[:, mask]
        X_val_ablated = X_val[:, mask]

        clf_abl = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=42)
        clf_abl.fit(X_tr_ablated, y_train)
        p_abl = clf_abl.predict_proba(X_val_ablated)[:, 1]
        eer_abl, _ = compute_eer(y_val, p_abl)
        auc_abl = roc_auc_score(y_val, p_abl) * 100.0

        results[f"ABLATION_DROP_{group_name.upper()}"] = {
            "remaining_features": int(np.sum(mask)),
            "eer_pct": eer_abl,
            "roc_auc_pct": round(auc_abl, 2),
        }

    return results
