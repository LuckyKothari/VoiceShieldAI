"""Vision Preprocessing and Model Configuration."""

from pydantic import BaseModel, Field


class VisionConfig(BaseModel):
    """Configuration for image face detection, cropping, and artifact analysis."""

    target_image_size: tuple[int, int] = Field(default=(224, 224), description="Target height and width (H, W)")
    face_margin_ratio: float = Field(default=0.20, ge=0.0, le=1.0, description="Margin expansion around detected face")
    min_face_size: tuple[int, int] = Field(default=(40, 40), description="Minimum face bounding box dimensions")
    face_detection_scale_factor: float = Field(default=1.1, ge=1.01, le=2.0)
    face_detection_min_neighbors: int = Field(default=4, ge=1)

    # Normalization Constants (ImageNet standards)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Anomaly Heatmap Configuration
    heatmap_grid_size: tuple[int, int] = (7, 7)
