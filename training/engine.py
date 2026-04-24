"""
Training engine -- complete train/eval loop for SelfPruningNet on CIFAR-10.

Responsibilities:
  - Data loading (torchvision CIFAR-10)
  - Training loop with adaptive lambda sparsity loss
  - Per-epoch evaluation
  - Post-training hard mask application
  - Returning a structured result dict for the experiment tracker
"""

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from models.network import SelfPruningNet
from training.sparsity import adaptive_lambda, compute_layer_sparsity, gate_stats

logger = logging.getLogger(__name__)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_dataloaders(
    data_dir: Path,
    batch_size: int = 128,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Download CIFAR-10 if needed and return (train_loader, test_loader).

    num_workers defaults to 0 (single-process) for Windows compatibility.
    On Linux with CUDA, set num_workers=2 or higher for better throughput.
    """
    use_cuda = torch.cuda.is_available()
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    train_ds = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=True, transform=train_transform
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=False, download=True, transform=test_transform
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_cuda,
    )
    return train_loader, test_loader


def evaluate(
    model: SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute top-1 accuracy on *loader*.  Returns accuracy in [0, 100]."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    model.train()
    return 100.0 * correct / total


def train(
    run_id: str,
    base_lambda: float = 1.0,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 128,
    data_dir: Path = Path("data"),
    outputs_dir: Path = Path("outputs"),
    warmup_epochs: int = 3,
    freeze_threshold: float = 1e-3,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train SelfPruningNet with adaptive sparsity regularisation.

    Parameters
    ----------
    run_id:
        Unique identifier for this run (used when saving artefacts).
    base_lambda:
        Base regularisation strength for the adaptive scheduler.
        With normalised (mean) sparsity loss, good range is 0.5 to 5.0.
    epochs:
        Total training epochs.
    lr:
        Adam learning rate.
    batch_size:
        Training mini-batch size.
    data_dir:
        Directory where CIFAR-10 is downloaded / cached.
    outputs_dir:
        Directory for saving model checkpoints.
    warmup_epochs:
        Number of epochs for the linear lambda warm-up.
    freeze_threshold:
        Gate value below which gates are permanently frozen each epoch.
    progress_callback:
        If provided, called at the end of each epoch with a dict containing
        epoch, train_loss, train_acc, test_acc, sparsity, current_lambda.
        The FastAPI SSE endpoint uses this to stream progress.

    Returns
    -------
    dict with keys: run_id, lambda, test_acc, sparsity_pct, epochs,
                    layer_sparsity, gate_histogram_path, model_path, gate_stats
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Training run %s on %s | lambda=%.4f epochs=%d lr=%.5f",
        run_id, device, base_lambda, epochs, lr,
    )

    train_loader, test_loader = build_dataloaders(data_dir, batch_size)
    model = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Cosine annealing over the full run
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_model_path = outputs_dir / f"model_{run_id}.pt"
    convergence_epoch = epochs

    amp_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(amp_device, enabled=device.type == "cuda")

    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        running_loss = correct = total = 0

        lam = adaptive_lambda(base_lambda, epoch, epochs, warmup_epochs)

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                ce_loss = criterion(logits, labels)
                s_loss = model.sparsity_loss()
                loss = ce_loss + lam * s_loss

            scaler.scale(loss).backward()
            # Gradient clipping prevents gate_scores from exploding
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            predicted = logits.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        # Freeze gates that are already effectively dead
        model.freeze_all_dead_gates(freeze_threshold)

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        test_acc = evaluate(model, test_loader, device)
        sparsity = model.global_sparsity()

        if test_acc > best_acc:
            best_acc = test_acc
            convergence_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)

        elapsed = time.time() - epoch_start
        logger.info(
            "Epoch %3d/%d | loss=%.4f | train_acc=%.1f%% | test_acc=%.1f%% "
            "| sparsity=%.1f%% | lambda=%.5f | %.1fs",
            epoch + 1, epochs, train_loss, train_acc, test_acc,
            sparsity * 100, lam, elapsed,
        )

        if progress_callback is not None:
            progress_callback({
                "epoch": epoch + 1,
                "total_epochs": epochs,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
                "test_acc": round(test_acc, 2),
                "sparsity_pct": round(sparsity * 100, 2),
                "current_lambda": round(lam, 6),
            })

    # -----------------------------------------------------------------------
    # Post-training: load best checkpoint, apply hard mask, collect metrics
    # -----------------------------------------------------------------------
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.apply_hard_masks()

    final_acc = evaluate(model, test_loader, device)
    final_sparsity = model.global_sparsity()
    layer_sp = compute_layer_sparsity(model)
    g_stats = gate_stats(model)

    logger.info(
        "Run %s complete | best_acc=%.2f%% | final_acc=%.2f%% | sparsity=%.1f%%",
        run_id, best_acc, final_acc, final_sparsity * 100,
    )

    # Save the hard-masked model (production artefact)
    torch.save(model.state_dict(), best_model_path)

    return {
        "run_id": run_id,
        "lambda": base_lambda,
        "test_acc": round(final_acc, 4),
        "best_acc": round(best_acc, 4),
        "sparsity_pct": round(final_sparsity * 100, 4),
        "epochs": epochs,
        "convergence_epoch": convergence_epoch,
        "layer_sparsity": layer_sp,
        "gate_stats": g_stats,
        "model_path": str(best_model_path),
    }
