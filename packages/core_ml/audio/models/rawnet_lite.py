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
        Conv1d = _DummyModule
        BatchNorm1d = _DummyModule
        LeakyReLU = _DummyModule
        MaxPool1d = _DummyModule
        AdaptiveAvgPool1d = _DummyModule
        Flatten = _DummyModule
        Linear = _DummyModule
        Sigmoid = _DummyModule
    nn = _DummyNN()  # type: ignore[assignment]


class RawResidualBlock(nn.Module):
    """1D Residual convolutional block for raw audio waveforms."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(stride)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.MaxPool1d(stride),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = cast(torch.Tensor, self.shortcut(x))
        out = self.leaky_relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.pool(out)
        out = out + res
        return cast(torch.Tensor, self.leaky_relu(out))


class RawNetLite(nn.Module):
    """Lightweight Raw waveform CNN baseline for comparative anti-spoofing."""

    def __init__(self, num_classes: int = 1, in_channels: int = 1) -> None:
        super().__init__()
        # Front-end Sinc/1D convolution bank
        self.frontend = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=128, stride=4, padding=64, bias=False),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool1d(4),
        )

        # Residual Feature Extraction
        self.res_blocks = nn.Sequential(
            RawResidualBlock(32, 32, stride=2),
            RawResidualBlock(32, 64, stride=2),
            RawResidualBlock(64, 64, stride=2),
            RawResidualBlock(64, 128, stride=2),
        )

        # Attentive Statistical Pooling
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for raw audio waveform tensor (B, 1, num_samples) or (B, num_samples)."""
        if x.ndim == 2:
            x = x.unsqueeze(1)

        feat = cast(torch.Tensor, self.frontend(x))
        feat = cast(torch.Tensor, self.res_blocks(feat))
        pooled = self.pool(feat).squeeze(-1)
        logits = cast(torch.Tensor, self.classifier(pooled))
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns synthetic probability in [0.0, 1.0]."""
        with torch.no_grad():
            logits = self.forward(x)
            return cast(torch.Tensor, torch.sigmoid(logits))
