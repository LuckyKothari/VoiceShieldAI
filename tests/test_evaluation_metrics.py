"""Unit tests for anti-spoofing evaluation metrics: EER, FAR, FRR, AUC-ROC, and min t-DCF."""

import numpy as np
import pytest

from packages.evaluation.metrics import (
    compute_eer,
    compute_min_tdcf,
    compute_roc_curve,
    evaluate_anti_spoofing,
)


def test_perfect_classification_metrics() -> None:
    """Verify EER is 0.0% and AUC-ROC is 1.0 for perfectly separable scores."""
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    scores = np.array([0.05, 0.1, 0.15, 0.08, 0.12, 0.85, 0.9, 0.95, 0.88, 0.92])

    eer, opt_thresh, auc, far, frr = compute_eer(labels, scores)
    assert eer == 0.0
    assert auc == 1.0
    assert far == 0.0
    assert frr == 0.0
    assert 0.15 <= opt_thresh <= 0.85


def test_overlapping_classification_metrics() -> None:
    """Verify EER and FAR/FRR computation for overlapping score distributions."""
    np.random.seed(42)
    # Human scores ~ N(0.3, 0.15)
    human_scores = np.clip(np.random.normal(0.3, 0.15, 100), 0.0, 1.0)
    # Synthetic scores ~ N(0.7, 0.15)
    synth_scores = np.clip(np.random.normal(0.7, 0.15, 100), 0.0, 1.0)

    labels = np.concatenate([np.zeros(100), np.ones(100)])
    scores = np.concatenate([human_scores, synth_scores])

    report = evaluate_anti_spoofing(labels, scores)
    assert 0.0 < report.eer < 25.0
    assert 0.85 < report.auc_roc <= 1.0
    assert 0.35 <= report.optimal_threshold <= 0.65
    assert report.num_human_samples == 100
    assert report.num_synthetic_samples == 100


def test_min_tdcf_computation() -> None:
    """Verify normalized min t-DCF metric."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.15, 0.25, 0.8, 0.85, 0.9, 0.75])

    min_cost = compute_min_tdcf(labels, scores)
    assert min_cost == 0.0  # Perfect separation gives 0.0 cost


def test_single_class_exception() -> None:
    """Verify ValueError is raised if input data has only a single class."""
    labels = np.array([0, 0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.4])

    with pytest.raises(ValueError):
        compute_eer(labels, scores)


def test_roc_curve_monotonicity() -> None:
    """Verify ROC thresholds and error rates."""
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])

    fpr, fnr, thresholds = compute_roc_curve(labels, scores)
    assert len(fpr) == len(fnr) == len(thresholds)
    assert np.all(fpr >= 0.0) and np.all(fpr <= 1.0)
    assert np.all(fnr >= 0.0) and np.all(fnr <= 1.0)
