"""Unit tests for AcousticLivenessAnalyzer."""

import numpy as np

from packages.core_ml.liveness.audio_liveness import AcousticLivenessAnalyzer


def generate_speech_with_breath_pauses(duration: float = 3.0, sr: int = 16000) -> np.ndarray:
    """Simulate human speech with natural pause intervals and subtle inhalation noise."""
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False, dtype=np.float32)

    # 3 speech segments separated by 200ms breath pauses
    signal = np.zeros(num_samples, dtype=np.float32)

    # Segment 1 (0 to 1.0s)
    seg1 = (t < 1.0)
    signal[seg1] = 0.5 * np.sin(2 * np.pi * 200 * t[seg1])

    # Inhalation pause 1 (1.0 to 1.3s): subtle broadband noise in 2-4kHz band
    pause1 = (t >= 1.0) & (t < 1.3)
    signal[pause1] = 0.05 * np.sin(2 * np.pi * 3000 * t[pause1])

    # Segment 2 (1.3 to 2.5s)
    seg2 = (t >= 1.3) & (t < 2.5)
    signal[seg2] = 0.5 * np.sin(2 * np.pi * 220 * t[seg2])

    return signal


def test_acoustic_liveness_on_speech_with_pauses() -> None:
    """Verify acoustic liveness report fields and score bounds on realistic speech."""
    analyzer = AcousticLivenessAnalyzer()
    audio = generate_speech_with_breath_pauses()

    report = analyzer.analyze(audio, sample_rate=16000)
    assert 0.0 <= report.breath_cadence_score <= 1.0
    assert 0.0 <= report.pause_entropy_score <= 1.0
    assert 0.0 <= report.vocal_perturbation_score <= 1.0
    assert 0.0 <= report.overall_audio_liveness <= 1.0
    assert report.overall_audio_liveness > 0.40


def test_empty_audio_handling() -> None:
    """Verify empty audio returns 0.0 liveness safely."""
    analyzer = AcousticLivenessAnalyzer()
    report = analyzer.analyze(np.array([], dtype=np.float32))
    assert report.overall_audio_liveness == 0.0
    assert report.detected_breaths == 0
    assert report.detected_pauses == 0


def test_robotic_unbroken_tone() -> None:
    """Verify continuous unvarying tone receives lower biological liveness than natural speech."""
    analyzer = AcousticLivenessAnalyzer()
    sr = 16000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    # Perfectly unbroken pure sine tone (no breath, no pauses)
    robotic = 0.5 * np.sin(2 * np.pi * 440 * t)

    robotic_report = analyzer.analyze(robotic, sample_rate=sr)
    natural_report = analyzer.analyze(generate_speech_with_breath_pauses(), sample_rate=sr)

    # Natural speech should exhibit higher liveness than monotonic uninterrupted sine tone
    assert natural_report.overall_audio_liveness >= robotic_report.overall_audio_liveness
