"""Unit tests for VisualDeepfakeCNN architecture and CAM anomaly heatmap extraction."""

import torch

from packages.core_ml.vision.models.xception_net import VisualDeepfakeCNN


def test_visual_deepfake_cnn_forward_shapes() -> None:
    """Verify VisualDeepfakeCNN output logits (B, 1) and heatmap grid (B, 1, 7, 7)."""
    batch_size = 2
    model = VisualDeepfakeCNN(in_channels=4, num_classes=1)
    model.eval()

    input_tensor = torch.randn(batch_size, 4, 224, 224)

    # Standard forward
    logits = model(input_tensor)
    assert logits.shape == (batch_size, 1)

    # Forward with Anomaly Heatmap
    probs, heatmap = model.forward_with_heatmap(input_tensor)
    assert probs.shape == (batch_size, 1)
    assert heatmap.shape == (batch_size, 1, 7, 7)
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
    assert torch.all(heatmap >= 0.0) and torch.all(heatmap <= 1.0)


def test_visual_deepfake_cnn_parameter_count() -> None:
    """Verify VisualDeepfakeCNN parameter count is under 2.8M for edge efficiency."""
    model = VisualDeepfakeCNN()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params < 2_800_000, f"Model has {total_params} params, exceeding 2.8M budget."


def test_visual_deepfake_cnn_backward_pass() -> None:
    """Verify gradients backpropagate through 4-channel stem and separable blocks."""
    model = VisualDeepfakeCNN(in_channels=4, num_classes=1)
    model.train()

    inputs = torch.randn(2, 4, 224, 224, requires_grad=True)
    target = torch.tensor([[1.0], [0.0]])

    logits = model(inputs)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    loss.backward()

    assert inputs.grad is not None
    assert torch.any(inputs.grad != 0.0)
