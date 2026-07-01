"""Training / evaluation loops, metrics and small runtime helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import (
    PowerTraceDataset,
    estimate_dataset_mean_std,
    list_class_files,
    stratified_split,
)


def set_seed(seed: int) -> None:
    """Seed Python/NumPy/PyTorch RNGs for reproducible splits and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloaders(
    data_dir: Path,
    batch_size: int = 128,
    num_workers: int = 2,
    domain: str = "freq",
    normalize: str = "per_sample_zscore",
    seed: int = 42,
    dataset_zscore_subset: int = 200,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Create train/val/test dataloaders from a dataset directory.

    Returns the three loaders plus a ``split_counts`` dict for logging.
    """
    data_dir = Path(data_dir)
    disabled_files, enabled_files = list_class_files(data_dir)
    n_disabled, n_enabled = len(disabled_files), len(enabled_files)

    train_idx, val_idx, test_idx = stratified_split(n_disabled, n_enabled, seed=seed)

    ds_mean = ds_std = None
    if normalize == "dataset_zscore":
        ds_mean, ds_std = estimate_dataset_mean_std(
            data_dir, train_idx, sample_limit=dataset_zscore_subset, domain=domain
        )

    def _make(indices):
        return PowerTraceDataset(
            data_dir,
            indices=indices,
            domain=domain,
            normalize=normalize,
            dataset_mean=ds_mean,
            dataset_std=ds_std,
        )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(_make(train_idx), batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(_make(val_idx), batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(_make(test_idx), batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)

    counts = {
        "train": len(train_idx), "val": len(val_idx), "test": len(test_idx),
        "n_disabled": n_disabled, "n_enabled": n_enabled,
    }
    return train_loader, val_loader, test_loader, counts


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == targets).float().mean().item()


def _train_one_epoch(model, loader, device, criterion, optimizer) -> Tuple[float, float]:
    model.train()
    total_loss = total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_acc += _accuracy(logits.detach(), y)
        n += 1
    return total_loss / max(n, 1), total_acc / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device, criterion: Optional[nn.Module] = None) -> Tuple[float, float]:
    """Return ``(mean_loss, mean_accuracy)`` over ``loader``."""
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = total_acc = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        total_acc += _accuracy(logits, y)
        n += 1
    return total_loss / max(n, 1), total_acc / max(n, 1)


@dataclass
class Metrics:
    """Binary-classification metrics (positive class = Trojan present)."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    tp: int
    fp: int
    tn: int
    fn: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "accuracy": self.accuracy, "precision": self.precision,
            "recall": self.recall, "f1": self.f1, "fpr": self.fpr,
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
        }

    def format_report(self) -> str:
        total = self.tp + self.fp + self.tn + self.fn
        return (
            f"Samples: {total}\n"
            f"Confusion  TP={self.tp}  FP={self.fp}  TN={self.tn}  FN={self.fn}\n"
            f"Accuracy         : {self.accuracy * 100:.2f}%\n"
            f"Precision        : {self.precision * 100:.2f}%\n"
            f"Recall (TPR)     : {self.recall * 100:.2f}%\n"
            f"F1 score         : {self.f1 * 100:.2f}%\n"
            f"False-positive rate: {self.fpr * 100:.2f}%"
        )


@torch.no_grad()
def classification_metrics(model, loader, device) -> Metrics:
    """Compute accuracy/precision/recall/F1/FPR over ``loader``."""
    model.eval()
    tp = fp = tn = fn = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        preds = model(x).argmax(dim=1)
        tp += int(((preds == 1) & (y == 1)).sum().item())
        fp += int(((preds == 1) & (y == 0)).sum().item())
        tn += int(((preds == 0) & (y == 0)).sum().item())
        fn += int(((preds == 0) & (y == 1)).sum().item())

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return Metrics(accuracy, precision, recall, f1, fpr, tp, fp, tn, fn)


def cosine_warmup_scheduler(optimizer, epochs: int, warmup_epochs: int):
    """LambdaLR with linear warm-up followed by cosine decay to zero."""
    total = max(epochs, 1)
    warm = max(warmup_epochs, 0)

    def lr_lambda(epoch: int) -> float:
        if warm > 0 and epoch < warm:
            return float(epoch + 1) / float(warm)
        progress = (epoch - warm) / max(total - warm, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    *,
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.02,
    scheduler: str = "cosine",
    warmup_epochs: int = 2,
    patience: int = 5,
    config: Optional[dict] = None,
    verbose: bool = True,
) -> dict:
    """Train ``model`` with early stopping on validation accuracy.

    Returns the best checkpoint dict ``{model, epoch, val_acc, config}`` (the
    model is also left with the best weights loaded).
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = cosine_warmup_scheduler(optimizer, epochs, warmup_epochs) if scheduler == "cosine" else None

    best_val = -1.0
    best_state: Optional[dict] = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = _train_one_epoch(model, train_loader, device, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, device, criterion)
        if sched is not None:
            sched.step()
        if verbose:
            print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
                  f"| val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_acc > best_val:
            best_val = va_acc
            best_state = {
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
                "val_acc": va_acc,
                "config": dict(config or {}),
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print("Early stopping triggered.")
                break

    if best_state is not None:
        model.load_state_dict(best_state["model"])
    return best_state or {"model": model.state_dict(), "epoch": 0, "val_acc": best_val,
                          "config": dict(config or {})}
