"""Unit tests for DualBranchSpectrogramCNN and RawNetLite deep learning models."""

import torch

from packages.core_ml.audio.models.rawnet_lite import RawNetLite
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN


def test_spectrogram_cnn_forward_and_shapes() -> None:
    """Verify DualBranchSpectrogramCNN output shape, logits, and probability bounds."""
    batch_size = 4
    n_mels = 128
    n_linear = 513
    time_frames = 94

    model = DualBranchSpectrogramCNN()
    model.eval()

    mel_input = torch.randn(batch_size, 1, n_mels, time_frames)
    linear_input = torch.randn(batch_size, 1, n_linear, time_frames)

    # Forward logits
    logits = model(mel_input, linear_input)
    assert logits.shape == (batch_size, 1)

    # Probabilities
    probs = model.predict_proba(mel_input, linear_input)
    assert probs.shape == (batch_size, 1)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)


def test_spectrogram_cnn_parameter_count() -> None:
    """Ensure DualBranchSpectrogramCNN is lightweight for edge/real-time inference (< 2.5M params)."""
    model = DualBranchSpectrogramCNN()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params < 2_500_000, f"Model has {total_params} parameters, exceeding 2.5M budget."


def test_spectrogram_cnn_backward_pass() -> None:
    """Verify gradients propagate cleanly through both branches."""
    model = DualBranchSpectrogramCNN()
    model.train()

    mel = torch.randn(2, 1, 128, 94, requires_grad=True)
    linear = torch.randn(2, 1, 513, 94, requires_grad=True)
    target = torch.tensor([[1.0], [0.0]])

    logits = model(mel, linear)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    loss.backward()

    assert mel.grad is not None
    assert linear.grad is not None
    assert torch.any(mel.grad != 0.0)
    assert torch.any(linear.grad != 0.0)


def test_rawnet_lite_forward_and_shapes() -> None:
    """Verify RawNetLite raw waveform processing shape (B, 1, 48000) and probability bounds."""
    batch_size = 3
    num_samples = 48000

    model = RawNetLite()
    model.eval()

    waveform = torch.randn(batch_size, 1, num_samples)
    logits = model(waveform)
    assert logits.shape == (batch_size, 1)

    probs = model.predict_proba(waveform)
    assert probs.shape == (batch_size, 1)
    assert torch.all(probs >= 0.0)
    assert torch.all(probs <= 1.0)


def test_rawnet_lite_parameter_count() -> None:
    """Ensure RawNetLite parameter count is < 1.5M."""
    model = RawNetLite()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params < 1_500_000, f"RawNetLite has {total_params} parameters, exceeding 1.5M budget."
