"""Comprehensive Multi-Axis Stress-Testing & Robustness Validation Suite.

Evaluates:
1. Multi-Channel & Codec Robustness (Clean, AMR-WB, G.711 Narrowband, Noisy Street 10dB, Lossy Packet Drop)
2. Adversarial Laundering Invariance (Jitter injection, spectral smoothing, evasion)
3. Feature Sub-Group Ablation & Contribution Analysis
4. Probabilistic Calibration & Reliability Metrics (EER, ROC-AUC, Brier Score, ECE)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import random
import sys
import time

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

from packages.core_ml.audio.classifier import extract_acoustic_fingerprint
from packages.core_ml.evaluation.ablation import run_feature_ablation_study
from packages.core_ml.evaluation.adversarial_laundering import apply_adversarial_laundering
from packages.core_ml.evaluation.channel_simulator import simulate_degraded_channel
from packages.core_ml.evaluation.metrics import compute_comprehensive_metrics

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("vocalshield.stress_test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Comprehensive Deepfake Robustness Stress Test")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=r"C:\Users\LUCKY\.cache\kagglehub\datasets\mohammedabdeldayem\the-fake-or-real-dataset\versions\2\for-norm\for-norm",
        help="Dataset root path",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=r"packages\core_ml\audio\models\weights\voice_spoof_detector.joblib",
        help="Path to trained model",
    )
    parser.add_argument("--test-samples", type=int, default=200, help="Number of test samples per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    model_path = Path(args.model_path)
    if not model_path.is_file():
        logger.error("Trained model not found at: %s", model_path)
        sys.exit(1)

    clf = joblib.load(str(model_path))
    logger.info("Loaded trained model from %s | Expected features: %d", model_path, getattr(clf, "n_features_in_", 174))

    root = Path(args.dataset_root)
    test_real_paths = list((root / "testing" / "real").glob("*.wav"))[: args.test_samples]
    test_fake_paths = list((root / "testing" / "fake").glob("*.wav"))[: args.test_samples]

    logger.info("Loaded %d Real and %d Fake test audio samples for multi-axis stress testing.", len(test_real_paths), len(test_fake_paths))

    # Read raw audio signals into memory
    def load_audio_list(paths: list[Path]) -> list[np.ndarray]:
        signals = []
        for p in paths:
            try:
                sig, sr = sf.read(str(p), dtype="float32")
                if sig.ndim > 1:
                    sig = np.mean(sig, axis=1)
                if sr != 16000:
                    sig = librosa.resample(sig, orig_sr=sr, target_sr=16000)
                signals.append(sig)
            except Exception:
                pass
        return signals

    real_audios = load_audio_list(test_real_paths)
    fake_audios = load_audio_list(test_fake_paths)

    # -------------------------------------------------------------
    # Axis 1: Channel & Codec Degradation Stress Test
    # -------------------------------------------------------------
    channels = ["clean", "voip_amr_wb", "telephony_g711", "noisy_street", "lossy_packet_drop"]
    channel_results = {}

    print("\n" + "=" * 80)
    print("AXIS 1: CHANNEL & CODEC TRANSMISSION ROBUSTNESS BENCHMARK")
    print("=" * 80)

    for ch in channels:
        X_test, y_test = [], []
        for sig in real_audios:
            deg = simulate_degraded_channel(sig, sr=16000, condition=ch)
            X_test.append(extract_acoustic_fingerprint(deg, sr=16000))
            y_test.append(0.0)

        for sig in fake_audios:
            deg = simulate_degraded_channel(sig, sr=16000, condition=ch)
            X_test.append(extract_acoustic_fingerprint(deg, sr=16000))
            y_test.append(1.0)

        X_mat = np.array(X_test, dtype=np.float32)
        y_mat = np.array(y_test, dtype=np.float32)

        preds = clf.predict_proba(X_mat)[:, 1]
        metrics = compute_comprehensive_metrics(y_mat, preds)
        channel_results[ch] = metrics

        print(f"Condition: {ch:<20} | Accuracy: {metrics['accuracy_pct']:6.2f}% | EER: {metrics['eer_pct']:6.2f}% | ROC-AUC: {metrics['roc_auc_pct']:6.2f}% | Brier: {metrics['brier_score']:.4f}")

    # -------------------------------------------------------------
    # Axis 2: Adversarial Laundering & Evasion Stress Test
    # -------------------------------------------------------------
    attacks = ["clean", "jitter_injection", "spectral_smoothing", "full_evasion"]
    attack_results = {}

    print("\n" + "=" * 80)
    print("AXIS 2: ADVERSARIAL ARTIFACT-LAUNDERING EVASION BENCHMARK")
    print("=" * 80)

    for atk in attacks:
        X_test, y_test = [], []
        for sig in real_audios:
            # Clean real human
            X_test.append(extract_acoustic_fingerprint(sig, sr=16000))
            y_test.append(0.0)

        for sig in fake_audios:
            # Attacked/laundered fake voice
            laundered = apply_adversarial_laundering(sig, sr=16000, attack_type=atk) if atk != "clean" else sig
            X_test.append(extract_acoustic_fingerprint(laundered, sr=16000))
            y_test.append(1.0)

        X_mat = np.array(X_test, dtype=np.float32)
        y_mat = np.array(y_test, dtype=np.float32)

        preds = clf.predict_proba(X_mat)[:, 1]
        metrics = compute_comprehensive_metrics(y_mat, preds)
        attack_results[atk] = metrics

        print(f"Adversarial Attack: {atk:<20} | Accuracy: {metrics['accuracy_pct']:6.2f}% | EER: {metrics['eer_pct']:6.2f}% | ROC-AUC: {metrics['roc_auc_pct']:6.2f}% | ECE: {metrics['ece_pct']:5.2f}%")

    # -------------------------------------------------------------
    # Axis 3: Feature Group Ablation Study
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("AXIS 3: FEATURE GROUP DISCRIMINATIVE ABLATION STUDY")
    print("=" * 80)

    # Build matrix from clean test audios
    X_clean = np.array([extract_acoustic_fingerprint(s, 16000) for s in real_audios] + [extract_acoustic_fingerprint(s, 16000) for s in fake_audios], dtype=np.float32)
    y_clean = np.array([0.0] * len(real_audios) + [1.0] * len(fake_audios), dtype=np.float32)

    # 80/20 train/val split for ablation
    indices = np.arange(len(X_clean))
    np.random.shuffle(indices)
    split_idx = int(0.70 * len(indices))
    tr_idx, val_idx = indices[:split_idx], indices[split_idx:]

    ablation_res = run_feature_ablation_study(X_clean[tr_idx], y_clean[tr_idx], X_clean[val_idx], y_clean[val_idx])

    for k, v in ablation_res.items():
        print(f"{k:<35} -> EER: {v['eer_pct']:6.2f}% | ROC-AUC: {v['roc_auc_pct']:6.2f}%")

    print("\n" + "=" * 80)
    print("STRESS TEST COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
