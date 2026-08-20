"""VocalShield AI Vision Processing and Visual Deepfake Detection Package."""

from packages.core_ml.vision.classifier import ImageDeepfakeClassifier, ImagePrediction
from packages.core_ml.vision.config import VisionConfig
from packages.core_ml.vision.models.xception_net import VisualDeepfakeCNN
from packages.core_ml.vision.preprocessor import (
    FaceCropResult,
    VisionPreprocessor,
    VisionProcessingError,
)

__all__ = [
    "VisionConfig",
    "VisionPreprocessor",
    "VisionProcessingError",
    "FaceCropResult",
    "VisualDeepfakeCNN",
    "ImageDeepfakeClassifier",
    "ImagePrediction",
]
