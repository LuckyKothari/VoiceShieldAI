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


class SqueezeExcitationBlock(nn.Module):
    """Squeeze-and-Excitation channel attention mechanism."""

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


class ResidualConvBlock(nn.Module):
    """Residual convolutional block with Squeeze-and-Excitation attention."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitationBlock(out_channels)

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


class DualBranchSpectrogramCNN(nn.Module):
    """Dual-branch CNN capturing vocal timbre (Mel) and vocoder micro-artifacts (Linear STFT)."""

    def __init__(self, num_classes: int = 1, temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = max(temperature, 0.1)

        # Branch 1: Log-Mel Stream (1, 128, T)
        self.mel_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.mel_blocks = nn.Sequential(
            ResidualConvBlock(32, 32, stride=1),
            ResidualConvBlock(32, 64, stride=2),
            ResidualConvBlock(64, 64, stride=2),
        )
        self.mel_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Branch 2: Linear STFT Stream (1, 513, T)
        self.linear_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=(4, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.linear_blocks = nn.Sequential(
            ResidualConvBlock(32, 32, stride=1),
            ResidualConvBlock(32, 64, stride=2),
            ResidualConvBlock(64, 64, stride=2),
        )
        self.linear_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Cross-Branch Fusion Classifier
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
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
                    nn.init.constant_(m.bias, 0.0)

    def forward_features(self, mel: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        """Extract fused embeddings from both branches."""
        # Mel branch
        x_mel = cast(torch.Tensor, self.mel_stem(mel))
        x_mel = cast(torch.Tensor, self.mel_blocks(x_mel))
        x_mel = self.mel_pool(x_mel).flatten(1)  # (B, 64)

        # Linear branch
        x_lin = cast(torch.Tensor, self.linear_stem(linear))
        x_lin = cast(torch.Tensor, self.linear_blocks(x_lin))
        x_lin = self.linear_pool(x_lin).flatten(1)  # (B, 64)

        # Concat embeddings
        fused = torch.cat([x_mel, x_lin], dim=1)  # (B, 128)
        return fused

    def forward(self, mel: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw synthetic logits.

        Args:
            mel: Log-Mel spectrogram tensor of shape (B, 1, 128, T).
            linear: Linear STFT spectrogram tensor of shape (B, 1, 513, T).

        Returns:
            Logits tensor of shape (B, 1).
        """
        features = self.forward_features(mel, linear)
        logits = cast(torch.Tensor, self.fusion(features))
        return logits

    def predict_proba(self, mel: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
        """Forward pass returning temperature-calibrated synthetic probabilities in [0.0, 1.0]."""
        with torch.no_grad():
            logits = self.forward(mel, linear)
            scaled_logits = logits / self.temperature
            probs = torch.sigmoid(scaled_logits)
            return cast(torch.Tensor, probs)

    def save_weights(self, path: str) -> None:
        """Save model state dictionary to disk."""
        torch.save(self.state_dict(), path)

    def load_weights(self, path: str, map_location: str | torch.device = "cpu") -> None:
        """Load trained weights from a state dictionary checkpoint file."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.load_state_dict(state, strict=False)
