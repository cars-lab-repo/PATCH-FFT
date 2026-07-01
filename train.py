#!/usr/bin/env python
"""Train the PatchFFT dormant-Trojan detector.

Example (paper configuration, ~89.9% test accuracy)::

    python train.py --data_dir data/AES-T400_power_Temp25C --out checkpoints/patchfft.pt

The same command works for any dataset laid out as ``TrojanEnabled/`` vs.
``TrojanDisabled/`` CSV folders -- just point ``--data_dir`` at the folder you
want (e.g. any AES-T* power/EM Trojan variant, or any other configuration).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from patchfft import (
    PatchFFTClassifier,
    build_dataloaders,
    classification_metrics,
    get_device,
    set_seed,
    train_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the PatchFFT frequency-domain Transformer Trojan detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data
    p.add_argument("--data_dir", type=str, default="data/base",
                   help="Directory containing TrojanEnabled/ and TrojanDisabled/ "
                        "(any dataset with this layout works).")
    p.add_argument("--domain", choices=["freq", "time"], default="freq",
                   help="Input representation: rFFT log-magnitude (freq) or raw trace (time).")
    p.add_argument("--normalize", choices=["per_sample_zscore", "dataset_zscore", "none"],
                   default="per_sample_zscore")
    p.add_argument("--out", type=str, default="checkpoints/patchfft.pt",
                   help="Output checkpoint path (.pt).")
    # Optimisation
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.02)
    p.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--dim_ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patch_size", type=int, default=16)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    print(f"Device: {device} (CUDA available: {torch.cuda.is_available()})")
    print(f"Domain: {args.domain} | Normalize: {args.normalize} | Data: {args.data_dir}")

    train_loader, val_loader, test_loader, counts = build_dataloaders(
        data_dir=Path(args.data_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        domain=args.domain,
        normalize=args.normalize,
        seed=args.seed,
    )
    print(f"Split sizes | train={counts['train']} val={counts['val']} test={counts['test']} "
          f"(disabled={counts['n_disabled']}, enabled={counts['n_enabled']})")

    model = PatchFFTClassifier(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_ff=args.dim_ff,
        patch_size=args.patch_size,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    best = train_model(
        model, train_loader, val_loader, device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        scheduler=args.scheduler,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        config=vars(args),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best, out_path)
    print(f"Saved best model to {out_path} (val_acc={best['val_acc']:.4f})")

    metrics = classification_metrics(model, test_loader, device)
    print("\n=== Test-set evaluation ===")
    print(metrics.format_report())


if __name__ == "__main__":
    main()
