"""VocalShield AI Audio Processing and Anti-Spoofing Package."""

from packages.core_ml.audio.classifier import VoicePrediction, VoiceSpoofClassifier
from packages.core_ml.audio.config import AudioConfig, AudioMetadata
from packages.core_ml.audio.features import AudioFeatureBatch, SpectrogramExtractor
from packages.core_ml.audio.models.rawnet_lite import RawNetLite
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN
from packages.core_ml.audio.preprocessor import AudioPreprocessor, AudioProcessingError

__all__ = [
    "AudioConfig",
    "AudioMetadata",
    "AudioPreprocessor",
    "AudioProcessingError",
    "AudioFeatureBatch",
    "SpectrogramExtractor",
    "DualBranchSpectrogramCNN",
    "RawNetLite",
    "VoiceSpoofClassifier",
    "VoicePrediction",
]
