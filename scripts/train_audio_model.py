"""Training Pipeline for VocalShield AI Voice Anti-Spoofing Model.

Uses the 'mohammedabdeldayem/the-fake-or-real-dataset' from Kaggle (or local directory)
to train the DualBranchSpectrogramCNN on authentic human vs synthetic speech.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
from pathlib import Path
import random
import sys
import time
from typing import Sequence

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from packages.core_ml.audio.config import AudioConfig
from packages.core_ml.audio.features import SpectrogramExtractor
from packages.core_ml.audio.models.spectrogram_cnn import DualBranchSpectrogramCNN
from packages.core_ml.audio.preprocessor import AudioPreprocessor

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("vocalshield.train")

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}


class FakeOrRealAudioDataset(Dataset):
    """PyTorch Dataset for Real vs Fake audio dataset."""

    def __init__(
        self,
        file_paths: Sequence[Path],
        labels: Sequence[float],
        config: AudioConfig | None = None,
        cache_features: bool = False,
    ) -> None:
        self.file_paths = list(file_paths)
        self.labels = list(labels)
        self.config = config or AudioConfig()
        self.preprocessor = AudioPreprocessor(self.config)
        self.extractor = SpectrogramExtractor(self.config)
        self.cache_features = cache_features
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def __len__(self) -> int:
        return len(self.file_paths)

    def _load_audio_bytes(self, path: Path) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cache_features and idx in self._cache:
            mel, linear, label = self._cache[idx]
            return mel, linear, torch.tensor(label, dtype=torch.float32)

        file_path = self.file_paths[idx]
        label = self.labels[idx]

        try:
            audio_bytes = self._load_audio_bytes(file_path)
            chunks, meta = self.preprocessor.preprocess(audio_bytes)
            if not chunks:
                raise ValueError("No valid audio chunks generated")

            # Extract features for first chunk (or middle chunk)
            chunk_to_use = chunks[0] if len(chunks) == 1 else chunks[len(chunks) // 2]
            batch = self.extractor.extract_features([chunk_to_use], meta)
            torch_dict = batch.to_torch()

            # Shape: (1, 128, T) and (1, 513, T)
            mel_tensor = torch_dict["mel_spectrograms"].squeeze(0)  # (1, 128, T)
            linear_tensor = torch_dict["linear_spectrograms"].squeeze(0)  # (1, 513, T)

            # Ensure minimum time dimension of 94 (3.0s window standard)
            target_t = 94
            if mel_tensor.shape[-1] < target_t:
                pad_amt = target_t - mel_tensor.shape[-1]
                mel_tensor = nn.functional.pad(mel_tensor, (0, pad_amt))
                linear_tensor = nn.functional.pad(linear_tensor, (0, pad_amt))
            elif mel_tensor.shape[-1] > target_t:
                mel_tensor = mel_tensor[:, :, :target_t]
                linear_tensor = linear_tensor[:, :, :target_t]

        except Exception as exc:
            # Generate fallback silent sample if file is corrupted
            logger.debug("Failed to read audio %s: %s, using fallback", file_path, exc)
            mel_tensor = torch.zeros(1, 128, 94, dtype=torch.float32)
            linear_tensor = torch.zeros(1, 513, 94, dtype=torch.float32)

        if self.cache_features:
            self._cache[idx] = (mel_tensor, linear_tensor, label)

        return mel_tensor, linear_tensor, torch.tensor(label, dtype=torch.float32)


def discover_audio_dataset(dataset_dir: Path, max_samples: int | None = None) -> tuple[list[Path], list[float]]:
    """Scan dataset directory recursively and categorize real (0.0) and fake/synthetic (1.0) audio files."""
    real_paths: list[Path] = []
    fake_paths: list[Path] = []

    logger.info("Scanning dataset directory: %s", dataset_dir)
    for p in dataset_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue

        path_str = str(p).lower().replace("\\", "/")

        # Disambiguate Real vs Fake
        if any(keyword in path_str for keyword in ["/real", "/original", "for-original", "bonafide", "real_"]):
            real_paths.append(p)
        elif any(keyword in path_str for keyword in ["/fake", "/synth", "for-norm", "for-2sec", "spoof", "fake_"]):
            fake_paths.append(p)
        else:
            # Infer from parent folder name
            parent_name = p.parent.name.lower()
            if "real" in parent_name or "orig" in parent_name:
                real_paths.append(p)
            else:
                fake_paths.append(p)

    logger.info("Found %d authentic (real) files and %d synthetic (fake) files", len(real_paths), len(fake_paths))

    if not real_paths and not fake_paths:
        raise FileNotFoundError(f"No valid audio files (.wav, .mp3) found in {dataset_dir}")

    # Balance and cap samples if specified
    random.shuffle(real_paths)
    random.shuffle(fake_paths)

    if max_samples:
        per_class = max_samples // 2
        real_paths = real_paths[:per_class]
        fake_paths = fake_paths[:per_class]
        logger.info("Capped dataset to %d real and %d fake samples", len(real_paths), len(fake_paths))

    all_paths = real_paths + fake_paths
    all_labels = [0.0] * len(real_paths) + [1.0] * len(fake_paths)

    combined = list(zip(all_paths, all_labels))
    random.shuffle(combined)
    unzipped_paths, unzipped_labels = zip(*combined)

    return list(unzipped_paths), list(unzipped_labels)


def calculate_metrics(y_true: np.ndarray, y_pred_probs: np.ndarray) -> dict[str, float]:
    """Calculate classification accuracy, ROC-AUC, and Equal Error Rate (EER)."""
    preds_binary = (y_pred_probs >= 0.5).astype(np.float32)
    accuracy = float(np.mean(preds_binary == y_true))

    # Calculate ROC-AUC
    try:
        from sklearn.metrics import roc_auc_score, roc_curve

        auc = float(roc_auc_score(y_true, y_pred_probs))
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs, pos_label=1)
        fnr = 1.0 - tpr
        eer_idx = np.nanargmin(np.absolute(fnr - fpr))
        eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    except Exception:
        auc = 0.5
        eer = 0.5

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "roc_auc": round(auc * 100.0, 2),
        "eer": round(eer * 100.0, 2),
    }


def train_epoch(
    model: DualBranchSpectrogramCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for mel, linear, labels in tqdm(loader, desc="Training", leave=False):
        mel = mel.to(device)
        linear = linear.to(device)
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()
        logits = model(mel, linear)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(
    model: DualBranchSpectrogramCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_targets: list[float] = []
    all_probs: list[float] = []

    for mel, linear, labels in tqdm(loader, desc="Evaluating", leave=False):
        mel = mel.to(device)
        linear = linear.to(device)
        labels_dev = labels.to(device).unsqueeze(1)

        logits = model(mel, linear)
        loss = criterion(logits, labels_dev)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()

        total_loss += loss.item()
        num_batches += 1
        all_targets.extend(labels.numpy().tolist())
        all_probs.extend(probs.tolist())

    avg_loss = total_loss / max(num_batches, 1)
    metrics = calculate_metrics(np.array(all_targets), np.array(all_probs))
    return avg_loss, metrics


def download_dataset_via_kagglehub() -> Path:
    """Download the fake-or-real-dataset via kagglehub."""
    logger.info("Initializing dataset download via kagglehub...")
    import kagglehub

    dataset_path_str = kagglehub.dataset_download("mohammedabdeldayem/the-fake-or-real-dataset")
    dataset_path = Path(dataset_path_str)
    logger.info("Dataset available at: %s", dataset_path)
    return dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VocalShield Voice Anti-Spoofing Model")
    parser.add_argument("--dataset-path", type=str, default=None, help="Local path to fake-or-real dataset")
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(PROJECT_ROOT / "packages" / "core_ml" / "audio" / "models" / "weights" / "voice_spoof_cnn.pt"),
        help="Target output checkpoint path (.pt)",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--val-split", type=float, default=0.20, help="Validation set split ratio")
    parser.add_argument("--max-samples", type=int, default=None, help="Max total samples to load (for fast prototyping)")
    parser.add_argument("--cache-features", action="store_true", help="Cache extracted spectrogram tensors in memory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cpu', 'cuda', etc.)")
    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Determine device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Get dataset directory
    if args.dataset_path and Path(args.dataset_path).exists():
        dataset_dir = Path(args.dataset_path)
    else:
        dataset_dir = download_dataset_via_kagglehub()

    # Discover and prepare dataset files
    paths, labels = discover_audio_dataset(dataset_dir, max_samples=args.max_samples)
    total_samples = len(paths)
    val_size = int(total_samples * args.val_split)
    train_size = total_samples - val_size

    train_paths, val_paths = paths[:train_size], paths[train_size:]
    train_labels, val_labels = labels[:train_size], labels[train_size:]

    logger.info("Dataset Split: %d Training samples | %d Validation samples", len(train_paths), len(val_paths))

    # Initialize PyTorch Datasets & DataLoaders
    config = AudioConfig()
    train_dataset = FakeOrRealAudioDataset(train_paths, train_labels, config=config, cache_features=args.cache_features)
    val_dataset = FakeOrRealAudioDataset(val_paths, val_labels, config=config, cache_features=args.cache_features)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # Instantiate Model, Optimizer, and Loss
    model = DualBranchSpectrogramCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_metrics: dict[str, float] = {}

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("[START] Starting training for %d epochs...", args.epochs)
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        epoch_time = time.perf_counter() - epoch_t0

        logger.info(
            "Epoch [%02d/%02d] (%.1fs) | Train Loss: %.4f | Val Loss: %.4f | Acc: %.1f%% | ROC-AUC: %.1f%% | EER: %.1f%%",
            epoch,
            args.epochs,
            epoch_time,
            train_loss,
            val_loss,
            metrics["accuracy"],
            metrics["roc_auc"],
            metrics["eer"],
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = metrics
            model.save_weights(str(output_path))
            logger.info("[SAVED] Saved new best model checkpoint -> %s (Val Loss: %.4f)", output_path, val_loss)

    total_time = time.perf_counter() - start_time
    logger.info(
        "[COMPLETE] Training completed in %.1fs! Best Validation Metrics: Acc: %.1f%% | ROC-AUC: %.1f%% | EER: %.1f%%",
        total_time,
        best_metrics.get("accuracy", 0.0),
        best_metrics.get("roc_auc", 0.0),
        best_metrics.get("eer", 0.0),
    )


if __name__ == "__main__":
    main()
