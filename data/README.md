# Dataset

The traces are **not** included in this repository. Download a hardware-Trojan
power/EM side-channel dataset from IEEE DataPort and place it here before
training. Any such dataset works — the loader only cares about the folder
layout below, not the specific dataset or configuration names.

- IEEE DataPort: https://ieee-dataport.org/open-access/hardware-trojan-power-em-side-channel-dataset

## Expected layout

Each experiment folder must contain two subfolders of single-column CSV files
(one power/EM trace per file, `TrojanEnabled` = label 1, `TrojanDisabled` =
label 0):

```
data/
└── <any_config>/           # name it whatever you like
    ├── TrojanEnabled/      Sample_0.csv, Sample_1.csv, ...
    └── TrojanDisabled/     Sample_0.csv, Sample_1.csv, ...
```

Create one folder per AES-T* variant you downloaded and unzip its traces into
the two class subfolders. You can place any number of variants side by side, for
example:

```
data/
├── AES-T400_power_Temp25C/    { TrojanEnabled/, TrojanDisabled/ }
├── AES-T500_power_Temp25C/    { TrojanEnabled/, TrojanDisabled/ }
├── AES-T600_power_Temp25C/    { TrojanEnabled/, TrojanDisabled/ }
└── ...                        # AES-T700, T800, T1000, ... T2000, etc.
```

The folder names are arbitrary — only the `TrojanEnabled/` and `TrojanDisabled/`
subfolders matter, so you are free to use any dataset or naming scheme. You only
need the folder(s) for the variant you want to run, and you pass the one you
want with `--data_dir`.

## Notes

- Every CSV is a single column with one numeric sample per row (traces in the
  reference dataset are 2500 samples long, but any consistent length works —
  the model pads to a multiple of `patch_size` automatically).
- Comma-separated and whitespace-separated single-column files are both
  accepted; the delimiter is auto-detected.
- The train/validation/test split is derived deterministically from `--seed`
  (default 42), so training and inference always see the same test set.
