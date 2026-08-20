"""Voice Anti-Spoofing Deep Learning Neural Network Models."""

from packages.core_ml.audio.models.rawnet_lite import RawNetLite
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN

__all__ = ["DualBranchSpectrogramCNN", "RawNetLite"]
