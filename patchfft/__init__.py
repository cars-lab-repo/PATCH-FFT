"""PatchFFT: frequency-domain patch Transformer for dormant hardware Trojan detection.

Public API
----------
    from patchfft import (
        PowerTraceDataset,
        stratified_split,
        estimate_dataset_mean_std,
        PatchFFTClassifier,
        train_model,
        evaluate,
        classification_metrics,
        set_seed,
        get_device,
    )
"""

from .data import (
    PowerTraceDataset,
    stratified_split,
    estimate_dataset_mean_std,
    list_class_files,
)
from .model import PatchFFTClassifier
from .engine import (
    train_model,
    evaluate,
    classification_metrics,
    set_seed,
    get_device,
    build_dataloaders,
)

__version__ = "1.0.0"

__all__ = [
    "PowerTraceDataset",
    "stratified_split",
    "estimate_dataset_mean_std",
    "list_class_files",
    "PatchFFTClassifier",
    "train_model",
    "evaluate",
    "classification_metrics",
    "set_seed",
    "get_device",
    "build_dataloaders",
    "__version__",
]
