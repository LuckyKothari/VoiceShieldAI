from typing import Any, cast

try:
    import torch
    from torch import nn
except (ImportError, OSError):
    torch = None
    class _DummyModule:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self
        def modules(self) -> list[Any]:
            return []
        def parameters(self) -> list[Any]:
            return []
        def to(self, *args: Any, **kwargs: Any) -> Any:
            return self
        def eval(self) -> Any:
            return self
        def train(self, mode: bool = True) -> Any:
            return self
        def state_dict(self) -> dict[str, Any]:
            return {}
        def load_state_dict(self, *args: Any, **kwargs: Any) -> Any:
            pass
    class _DummyNN:
        Module = _DummyModule
        Sequential = _DummyModule
        Conv2d = _DummyModule
        BatchNorm2d = _DummyModule
        ReLU = _DummyModule
        AdaptiveAvgPool2d = _DummyModule
        Flatten = _DummyModule
        Linear = _DummyModule
        Sigmoid = _DummyModule
        LayerNorm = _DummyModule
        Dropout = _DummyModule
    nn = _DummyNN()  # type: ignore[assignment]


class SeparableConv2d(nn.Module):
    """Depthwise Separable 2D Convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.depthwise(x)
        out = self.pointwise(out)
        return cast(torch.Tensor, out)


class VisionSEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = cast(torch.Tensor, self.fc(x)).view(b, c, 1, 1)
        return x * scale


class XceptionResidualBlock(nn.Module):
    """Residual block with Separable Convolutions and SE Attention."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = SeparableConv2d(in_channels, out_channels, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = SeparableConv2d(out_channels, out_channels, stride=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = VisionSEBlock(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = cast(torch.Tensor, self.shortcut(x))
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + residual
        return cast(torch.Tensor, self.relu(out))


class VisualDeepfakeCNN(nn.Module):
    """Xception-style dual-domain deepfake detection CNN with Anomaly Heatmap Extraction."""

    def __init__(self, in_channels: int = 4, num_classes: int = 1, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = max(temperature, 0.1)

        # Stem (Processes 4-channel RGB + Laplacian input)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),  # 224x224 -> 112x112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Xception-style Separable Residual stages
        self.stage1 = XceptionResidualBlock(32, 64, stride=2)  # 112x112 -> 56x56
        self.stage2 = XceptionResidualBlock(64, 128, stride=2)  # 56x56 -> 28x28
        self.stage3 = XceptionResidualBlock(128, 192, stride=2)  # 28x28 -> 14x14
        self.stage4 = XceptionResidualBlock(192, 256, stride=2)  # 14x14 -> 7x7

        # Spatial Anomaly Activation Map (CAM) Head
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(256, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Global Pooling & Classification Head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, -1.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning raw logits (B, 1)."""
        x_stem = self.stem(x)
        x_s1 = self.stage1(x_stem)
        x_s2 = self.stage2(x_s1)
        x_s3 = self.stage3(x_s2)
        features = self.stage4(x_s3)  # (B, 256, 7, 7)

        pooled = self.pool(features).flatten(1)  # (B, 256)
        logits = cast(torch.Tensor, self.classifier(pooled))
        return logits

    def forward_with_heatmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (calibrated_probs, 7x7 spatial anomaly activation map)."""
        x_stem = self.stem(x)
        x_s1 = self.stage1(x_stem)
        x_s2 = self.stage2(x_s1)
        x_s3 = self.stage3(x_s2)
        features = self.stage4(x_s3)  # (B, 256, 7, 7)

        # Generate 7x7 spatial heatmap
        heatmap = cast(torch.Tensor, self.heatmap_head(features))  # (B, 1, 7, 7)

        # Classification
        pooled = self.pool(features).flatten(1)
        logits = cast(torch.Tensor, self.classifier(pooled))
        scaled_logits = logits / self.temperature
        probs = cast(torch.Tensor, torch.sigmoid(scaled_logits))

        return probs, heatmap
