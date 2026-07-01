"""Dataset and preprocessing utilities for PatchFFT.

The raw dataset consists of two folders of single-column CSV files, one power
trace per file:

    <data_dir>/TrojanEnabled/*.csv    -> label 1 (Trojan present)
    <data_dir>/TrojanDisabled/*.csv   -> label 0 (Trojan-free)

Each trace is optionally converted to the frequency domain via the real FFT
(rFFT) log-magnitude spectrum before per-sample z-score normalization.  This
frequency-domain representation is the core of the PatchFFT detector: a dormant
Trojan leaves a faint but consistent signature in the spectrum of the device's
power/EM side channel even when it is not actively triggered.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

ENABLED_DIR = "TrojanEnabled"
DISABLED_DIR = "TrojanDisabled"

_EPS = 1e-8


def list_class_files(data_dir: Path) -> Tuple[List[Path], List[Path]]:
    """Return sorted (disabled_files, enabled_files) CSV paths for ``data_dir``.

    Raises a clear error if either class folder is missing or empty so users
    immediately see whether the dataset was placed correctly.
    """
    data_dir = Path(data_dir)
    enabled_dir = data_dir / ENABLED_DIR
    disabled_dir = data_dir / DISABLED_DIR
    if not enabled_dir.is_dir() or not disabled_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{ENABLED_DIR}/' and '{DISABLED_DIR}/' subfolders under "
            f"'{data_dir}'. See data/README.md for dataset download and layout."
        )
    disabled_files = sorted(disabled_dir.glob("*.csv"))
    enabled_files = sorted(enabled_dir.glob("*.csv"))
    if not disabled_files or not enabled_files:
        raise RuntimeError(
            f"No CSV files found in one or both class folders under '{data_dir}'."
        )
    return disabled_files, enabled_files


def _load_trace(path: Path, dtype=np.float32) -> np.ndarray:
    """Load a single-column CSV power trace as a 1-D float array.

    Delimiter is auto-detected (comma vs. whitespace) so the loader is robust to
    the export format used by the IEEE DataPort dataset.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        head = f.read(256)
    if "," in head:
        x = np.loadtxt(path, dtype=dtype, delimiter=",")
    else:
        x = np.loadtxt(path, dtype=dtype)
    return np.asarray(x, dtype=dtype).reshape(-1)


def _to_frequency_domain(x: np.ndarray) -> np.ndarray:
    """rFFT log-magnitude spectrum: ``log1p(|rFFT(x)|)``."""
    spectrum = np.fft.rfft(x.astype(np.float32, copy=False))
    return np.log1p(np.abs(spectrum)).astype(np.float32)


class PowerTraceDataset(Dataset):
    """Power/EM side-channel traces for hardware-Trojan classification.

    Parameters
    ----------
    data_dir:
        Root directory containing ``TrojanEnabled/`` and ``TrojanDisabled/``.
    indices:
        Indices (into the concatenated ``[disabled..., enabled...]`` list) that
        belong to this split. Produced by :func:`stratified_split`.
    domain:
        ``"freq"`` (rFFT log-magnitude, default / paper setting) or ``"time"``
        (raw trace).
    normalize:
        ``"per_sample_zscore"`` (default), ``"dataset_zscore"`` or ``"none"``.
    dataset_mean / dataset_std:
        Required only for ``"dataset_zscore"`` (see
        :func:`estimate_dataset_mean_std`).
    """

    def __init__(
        self,
        data_dir: Path,
        indices: Sequence[int],
        domain: str = "freq",
        normalize: str = "per_sample_zscore",
        dataset_mean: Optional[float] = None,
        dataset_std: Optional[float] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if domain not in ("freq", "time"):
            raise ValueError(f"Unknown domain '{domain}' (expected 'freq' or 'time')")
        if normalize not in ("per_sample_zscore", "dataset_zscore", "none"):
            raise ValueError(f"Unknown normalize '{normalize}'")
        if normalize == "dataset_zscore" and (dataset_mean is None or dataset_std is None):
            raise ValueError("dataset_zscore requires dataset_mean and dataset_std")

        self.data_dir = Path(data_dir)
        self.domain = domain
        self.normalize = normalize
        self.dataset_mean = dataset_mean
        self.dataset_std = dataset_std
        self.dtype = dtype

        disabled_files, enabled_files = list_class_files(self.data_dir)
        # Canonical ordering: all disabled (label 0) then all enabled (label 1).
        self.samples: List[Tuple[Path, int]] = (
            [(p, 0) for p in disabled_files] + [(p, 1) for p in enabled_files]
        )
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[self.indices[idx]]
        x = _load_trace(path)

        if self.domain == "freq":
            x = _to_frequency_domain(x)

        if self.normalize == "per_sample_zscore":
            m = float(np.mean(x))
            s = float(np.std(x))
            x = (x - m) / (s if s > _EPS else _EPS)
        elif self.normalize == "dataset_zscore":
            s = float(self.dataset_std) if self.dataset_std is not None else 1.0
            x = (x - float(self.dataset_mean)) / (s if s > _EPS else _EPS)

        x_t = torch.from_numpy(np.ascontiguousarray(x)).to(self.dtype).unsqueeze(0)  # [1, T]
        y_t = torch.tensor(label, dtype=torch.long)
        return x_t, y_t


def stratified_split(
    n_disabled: int,
    n_enabled: int,
    seed: int = 42,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> Tuple[List[int], List[int], List[int]]:
    """Build stratified train/val/test indices over ``[disabled..., enabled...]``.

    Samples are laid out as ``[0 .. n_disabled-1]`` (label 0) followed by
    ``[n_disabled .. n_disabled + n_enabled - 1]`` (label 1). The split is
    class-balanced and fully determined by ``seed`` so results are reproducible.
    """
    if not 0.0 < train_frac < 1.0 or not 0.0 <= val_frac < 1.0 or train_frac + val_frac >= 1.0:
        raise ValueError("Require 0 < train_frac, 0 <= val_frac and train_frac + val_frac < 1")

    rng = np.random.default_rng(seed)
    disabled_idx = np.arange(0, n_disabled)
    enabled_idx = np.arange(n_disabled, n_disabled + n_enabled)
    rng.shuffle(disabled_idx)
    rng.shuffle(enabled_idx)

    def _split(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(arr)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        return arr[:n_train], arr[n_train:n_train + n_val], arr[n_train + n_val:]

    d_tr, d_va, d_te = _split(disabled_idx)
    e_tr, e_va, e_te = _split(enabled_idx)

    train_idx = np.concatenate([d_tr, e_tr])
    val_idx = np.concatenate([d_va, e_va])
    test_idx = np.concatenate([d_te, e_te])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def estimate_dataset_mean_std(
    data_dir: Path,
    indices: Sequence[int],
    sample_limit: Optional[int] = None,
    domain: str = "freq",
) -> Tuple[float, float]:
    """Estimate global mean/std over a subset of files for ``dataset_zscore``.

    Uses Welford's online algorithm for numerical stability. Only the first
    ``sample_limit`` files (in ``indices`` order) are read.
    """
    disabled_files, enabled_files = list_class_files(Path(data_dir))
    all_files = disabled_files + enabled_files

    n_total = 0
    mean = 0.0
    m2 = 0.0
    for count, idx in enumerate(indices):
        x = _load_trace(all_files[idx], dtype=np.float64)
        if domain == "freq":
            x = np.log1p(np.abs(np.fft.rfft(x)))
        for v in x:
            n_total += 1
            delta = v - mean
            mean += delta / n_total
            m2 += delta * (v - mean)
        if sample_limit is not None and (count + 1) >= sample_limit:
            break

    if n_total < 2:
        return float(mean), 1.0
    variance = m2 / (n_total - 1)
    std = math.sqrt(variance) if variance > 0 else 1.0
    return float(mean), float(std)
