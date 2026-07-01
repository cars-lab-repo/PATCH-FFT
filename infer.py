#!/usr/bin/env python
"""Run inference with a trained PatchFFT detector.

Three modes (they compose):

1. Test-set evaluation (default) - rebuilds the exact test split from the
   checkpoint config and reports accuracy / precision / recall / F1 / FPR::

       python infer.py --ckpt checkpoints/patchfft_base.pt --data_dir data/base

2. Single-trace prediction - classify one CSV power trace::

       python infer.py --ckpt checkpoints/patchfft_base.pt --trace path/to/Sample_7.csv

3. Frequency-saliency plot - save the input-level rFFT saliency for one test
   sample (the interpretability figure from the paper)::

       python infer.py --ckpt checkpoints/patchfft_base.pt --data_dir data/base \
           --visualize --sample_index 0 --save_fig saliency.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from patchfft import (
    PatchFFTClassifier,
    PowerTraceDataset,
    classification_metrics,
    estimate_dataset_mean_std,
    get_device,
    list_class_files,
    set_seed,
    stratified_split,
)
from patchfft.data import _load_trace, _to_frequency_domain, _EPS

CLASS_NAMES = {0: "TrojanDisabled (no Trojan)", 1: "TrojanEnabled (Trojan present)"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inference / evaluation for the PatchFFT Trojan detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ckpt", type=str, required=True, help="Trained checkpoint (.pt).")
    p.add_argument("--data_dir", type=str, default="data/base",
                   help="Dataset dir with TrojanEnabled/ and TrojanDisabled/ "
                        "(any dataset with this layout works; needed for "
                        "test-set evaluation / --visualize).")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--trace", type=str, default=None,
                   help="Classify a single CSV trace instead of the test set.")
    p.add_argument("--no_eval", action="store_true",
                   help="Skip test-set evaluation (e.g. when only using --trace).")
    p.add_argument("--visualize", action="store_true",
                   help="Save an input-level frequency-saliency plot for one test sample.")
    p.add_argument("--sample_index", type=int, default=0,
                   help="Test-set index used by --visualize.")
    p.add_argument("--save_fig", type=str, default="saliency.png",
                   help="Output path for the --visualize figure.")
    return p.parse_args()


def load_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PatchFFTClassifier.from_checkpoint(ckpt, device)
    model.eval()
    config = ckpt.get("config", {})
    return model, config


def build_test_dataset(data_dir: Path, config: dict) -> PowerTraceDataset:
    seed = config.get("seed", 42)
    domain = config.get("domain", "freq")
    normalize = config.get("normalize", "per_sample_zscore")

    disabled_files, enabled_files = list_class_files(data_dir)
    train_idx, _, test_idx = stratified_split(len(disabled_files), len(enabled_files), seed=seed)

    ds_mean = ds_std = None
    if normalize == "dataset_zscore":
        # Estimate from the TRAIN split, matching training, so normalization is identical.
        ds_mean, ds_std = estimate_dataset_mean_std(data_dir, train_idx, sample_limit=200, domain=domain)

    return PowerTraceDataset(
        data_dir, indices=test_idx, domain=domain, normalize=normalize,
        dataset_mean=ds_mean, dataset_std=ds_std,
    )


def preprocess_trace(path: Path, config: dict) -> torch.Tensor:
    """Preprocess a raw CSV trace exactly like training. Returns ``[1, 1, T]``."""
    domain = config.get("domain", "freq")
    normalize = config.get("normalize", "per_sample_zscore")
    x = _load_trace(Path(path))
    if domain == "freq":
        x = _to_frequency_domain(x)
    if normalize == "per_sample_zscore":
        s = float(np.std(x))
        x = (x - float(np.mean(x))) / (s if s > _EPS else _EPS)
    elif normalize == "dataset_zscore":
        print("[warning] dataset_zscore stats are not stored in the checkpoint; "
              "using per-sample z-score for this single trace.")
        s = float(np.std(x))
        x = (x - float(np.mean(x))) / (s if s > _EPS else _EPS)
    return torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def classify_trace(model, x: torch.Tensor, device: torch.device) -> None:
    logits = model(x.to(device))
    probs = logits.softmax(dim=1)[0].cpu().numpy()
    pred = int(logits.argmax(dim=1).item())
    print(f"Prediction : {pred} - {CLASS_NAMES[pred]}")
    print(f"Confidence : {probs[pred] * 100:.2f}%")
    print(f"Probabilities  P(no Trojan)={probs[0]:.4f}  P(Trojan)={probs[1]:.4f}")


def save_frequency_saliency(model, dataset, sample_index: int, device: torch.device,
                            save_fig: Path) -> None:
    """Backprop the predicted logit to the input spectrum and plot |grad|."""
    import matplotlib
    matplotlib.use("Agg")  # headless-safe
    import matplotlib.pyplot as plt

    if not 0 <= sample_index < len(dataset):
        raise IndexError(f"sample_index {sample_index} out of range [0, {len(dataset)})")

    x, y = dataset[sample_index]
    x = x.unsqueeze(0).to(device).float().requires_grad_(True)  # [1, 1, T]

    logits = model(x)
    pred = int(logits.argmax(dim=1).item())
    model.zero_grad(set_to_none=True)
    logits[0, pred].backward()

    saliency = np.abs(x.grad.detach().cpu().numpy()[0, 0])
    saliency = saliency / (saliency.max() + 1e-8)

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(saliency.shape[0]), saliency, linewidth=0.8)
    plt.xlabel("Frequency bin (rFFT)")
    plt.ylabel("Normalized |grad|")
    plt.title(f"Input frequency saliency - test sample {sample_index} "
              f"(true={int(y)}, pred={pred})")
    plt.tight_layout()
    save_fig = Path(save_fig)
    save_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_fig, dpi=150)
    plt.close()
    print(f"Saved frequency-saliency figure to {save_fig}")


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    model, config = load_checkpoint(Path(args.ckpt), device)
    print(f"Loaded checkpoint '{args.ckpt}' | config: {config or '(none stored)'}")

    if args.trace is not None:
        print(f"\n=== Single-trace prediction: {args.trace} ===")
        x = preprocess_trace(Path(args.trace), config)
        classify_trace(model, x, device)

    if args.visualize:
        print("\n=== Frequency-saliency visualization ===")
        dataset = build_test_dataset(Path(args.data_dir), config)
        save_frequency_saliency(model, dataset, args.sample_index, device, Path(args.save_fig))

    # Evaluate the full test set unless it was disabled or a single trace was requested.
    if not args.no_eval and args.trace is None:
        print("\n=== Test-set evaluation ===")
        dataset = build_test_dataset(Path(args.data_dir), config)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
        metrics = classification_metrics(model, loader, device)
        print(metrics.format_report())


if __name__ == "__main__":
    main()
