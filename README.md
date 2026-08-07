# PATCH-FFT: Dormant Hardware Trojan Detection

A frequency-domain **patch Transformer** that detects **dormant** hardware Trojans from power / electromagnetic (EM) side-channel traces. Even when a Trojan is *not* actively triggered, the tiny extra circuitry it adds leaves a faint but consistent signature in the frequency spectrum of the device's power draw. PATCH-FFT learns that signature directly from the real-FFT log-magnitude spectrum of each trace.

This repository reproduces the model and experiments from the related paper.

[Hasala Senevirathne](https://github.com/hasalasri) & [Amin Rezaei](https://github.com/r3zaei) </br>

---

## Highlights

- **Frequency-domain input.** Each trace is transformed with the real FFT and
  reduced to a `log1p(|rFFT|)` magnitude spectrum before classification.
- **Patch Transformer.** The spectrum is split into non-overlapping patches,
  each projected to a token; a learned `CLS` token aggregates the sequence for
  binary classification (Trojan present vs. absent).
- **Reproducible splits.** Train / validation / test partitions are derived
  deterministically from a seed, so training and inference always agree on the
  test set.
- **Interpretability.** `infer.py --visualize` produces an input-level
  frequency-saliency plot showing which spectral bins drive a prediction.
- **Dataset-agnostic.** The scripts work with **any** trace dataset laid out as
  `TrojanEnabled/` vs. `TrojanDisabled/` CSV folders — including every AES-T*
  power/EM Trojan variant on IEEE DataPort. Just point `--data_dir` at the
  folder you want.

---

## Repository structure

```
patchfft-trojan-detection/
├── train.py              # Script 1 — train the detector
├── infer.py              # Script 2 — evaluate / classify / visualize
├── patchfft/
│   ├── __init__.py
│   ├── data.py           # CSV loading, rFFT transform, z-score, stratified split
│   ├── model.py          # PatchFFTClassifier (patch Transformer encoder)
│   └── engine.py         # train/eval loops, metrics, dataloaders, helpers
├── data/
│   └── README.md         # dataset download + expected folder layout
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Installation

Python 3.9+ is required. A GPU is optional (CUDA is used automatically when
available; otherwise the code runs on CPU).

```bash
git clone <your-fork-url> patchfft-trojan-detection
cd patchfft-trojan-detection

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

For a CUDA build of PyTorch, use the official selector at
<https://pytorch.org/get-started/locally/>.

---

## Dataset

The traces are **not** bundled with this repository. Download the hardware-Trojan
power/EM side-channel dataset from IEEE DataPort and copy it into `data/`. Every
AES-T* variant works (e.g. `AES-T400_power_Temp25C`, `AES-T500_power_Temp25C`,
… `AES-T2000_power_Temp25C`) — any dataset works as long as each configuration
folder contains a `TrojanEnabled/` and a `TrojanDisabled/` subfolder of
single-column CSV traces.

- <https://ieee-dataport.org/open-access/hardware-trojan-power-em-side-channel-dataset>

**Where to copy the files.** Create one folder per AES-T* variant under `data/`
and unzip its traces into the two class subfolders:

```
data/
├── AES-T400_power_Temp25C/
│   ├── TrojanEnabled/       # label 1
│   └── TrojanDisabled/      # label 0
├── AES-T500_power_Temp25C/
│   ├── TrojanEnabled/
│   └── TrojanDisabled/
└── ...                      # one folder per variant you downloaded
```

Name the folders however you like — only the `TrojanEnabled/` and
`TrojanDisabled/` subfolders matter. Keep as many variants side by side as you
want; the scripts only ever read the one you pass to `--data_dir`. Each CSV is a
single-column power/EM trace (one sample per row). See
[`data/README.md`](data/README.md) for full details.

---

## Quick start

Replace `AES-T400_power_Temp25C` below with whichever variant folder you
downloaded.

### 1. Train

```bash
python train.py --data_dir data/AES-T400_power_Temp25C --out checkpoints/patchfft_AES-T400.pt
```

The script prints per-epoch train/validation metrics, saves the best checkpoint
(by validation accuracy), and reports final test-set metrics.

### 2. Run inference

```bash
python infer.py --ckpt checkpoints/patchfft_AES-T400.pt --data_dir data/AES-T400_power_Temp25C
```

This rebuilds the exact test split from the checkpoint and prints accuracy,
precision, recall, F1 and false-positive rate.

Classify a **single trace**:

```bash
python infer.py --ckpt checkpoints/patchfft_AES-T400.pt \
    --trace data/AES-T400_power_Temp25C/TrojanEnabled/Sample_7.csv
```

Produce the **frequency-saliency** figure for one test sample:

```bash
python infer.py --ckpt checkpoints/patchfft_AES-T400.pt --data_dir data/AES-T400_power_Temp25C \
    --visualize --sample_index 0 --save_fig saliency.png
```

---

## Running multiple configurations

Every configuration uses identical hyper-parameters; only the data folder
changes. List whatever variant folders you downloaded — the loop is not tied to
any particular set of names:

```bash
for cfg in AES-T400_power_Temp25C AES-T500_power_Temp25C AES-T600_power_Temp25C; do
    python train.py --data_dir data/$cfg --out checkpoints/patchfft_$cfg.pt
    python infer.py  --ckpt checkpoints/patchfft_$cfg.pt --data_dir data/$cfg
done
```

On the reference dataset and default split (`--seed 42`), the paper reports
**≈ 89.9%** test accuracy. Run the commands above to evaluate every variant
end-to-end.

> **Reproducibility note.** This repository uses a standard, fully-trained patch
> projection layer. Retrained accuracy may therefore differ slightly from the
> exact figure reported in the paper; the released checkpoints load and evaluate
> unchanged. See [Method](#method) for the architecture details.

---

## Method

1. **rFFT spectrum.** For a trace `x`, compute `X = log1p(|rfft(x)|)`.
2. **Per-sample normalization.** Z-score each spectrum (`(X − μ) / σ`).
3. **Patchify.** Split the spectrum into non-overlapping patches of
   `patch_size` bins; right-pad to a multiple of `patch_size`.
4. **Tokenize.** Linearly project each patch to a `d_model`-dim token and add
   fixed sinusoidal positional encodings.
5. **Encode.** Prepend a learned `CLS` token and run a Transformer encoder
   (`num_layers` layers, `nhead` heads).
6. **Classify.** A linear head on the final `CLS` token outputs the two logits.

### Default hyper-parameters (paper configuration)

| Parameter        | Value | Flag                 |
|------------------|-------|----------------------|
| Input domain     | freq  | `--domain`           |
| Normalization    | per-sample z-score | `--normalize` |
| Patch size       | 16    | `--patch_size`       |
| Model width      | 128   | `--d_model`          |
| Attention heads  | 8     | `--nhead`            |
| Encoder layers   | 4     | `--num_layers`       |
| Feed-forward dim | 256   | `--dim_ff`           |
| Dropout          | 0.1   | `--dropout`          |
| Optimizer        | AdamW | —                    |
| Learning rate    | 1e-3  | `--lr`               |
| Weight decay     | 1e-4  | `--weight_decay`     |
| LR schedule      | cosine + 2-epoch warm-up | `--scheduler`, `--warmup_epochs` |
| Label smoothing  | 0.02  | `--label_smoothing`  |
| Epochs           | 10    | `--epochs`           |
| Batch size       | 128   | `--batch_size`       |
| Seed             | 42    | `--seed`             |

Run `python train.py --help` or `python infer.py --help` for the full list.

---

## Programmatic use

The package is importable if you want to embed the detector in your own code:

```python
import torch
from patchfft import PatchFFTClassifier, build_dataloaders, classification_metrics, get_device

device = get_device()
train_loader, val_loader, test_loader, counts = build_dataloaders("data/base")
model = PatchFFTClassifier().to(device)
# ... train ...
print(classification_metrics(model, test_loader, device).format_report())
```

---

## Citation

```
@INPROCEEDINGS{PATCH-FFT,
  author = {Senevirathne, Hasala and Rezaei, Amin},
  booktitle={2026 IEEE 32nd International Symposium on On-Line Testing and Robust System Design (IOLTS)}, 
  title={PATCH-FFT: Unmasking Dormant Hardware Trojans with Patch-Based Frequency-Domain Transformers}, 
  year={2026},
  volume={},
  number={},
  pages={1-5},
  doi={10.1109/IOLTS69666.2026.11633744}
  }
```

---

## License

Released under the [MIT License](LICENSE).
