# Dataset

The traces are **not** included in this repository. Download them from the
IEEE DataPort *Hardware Trojan Power/EM Side-Channel Dataset* and place them
here before training.

- Dataset: https://ieee-dataport.org/open-access/hardware-trojan-power-em-side-channel-dataset

## Expected layout

Each experiment folder must contain two subfolders of single-column CSV files
(one power/EM trace per file, `TrojanEnabled` = label 1, `TrojanDisabled` =
label 0):

```
data/
├── base/
│   ├── TrojanEnabled/     Sample_0.csv, Sample_1.csv, ...
│   └── TrojanDisabled/    Sample_0.csv, Sample_1.csv, ...
├── t400/
│   ├── TrojanEnabled/
│   └── TrojanDisabled/
├── t800/
│   ├── TrojanEnabled/
│   └── TrojanDisabled/
└── t1600/
    ├── TrojanEnabled/
    └── TrojanDisabled/
```

The `base`, `t400`, `t800` and `t1600` folders correspond to the different
dormant-Trojan **trigger dwell configurations** evaluated in the paper (the
number of dormant cycles before the trigger condition is reached). You only
need the folder(s) for the configuration you want to reproduce.

## Notes

- Every CSV is a single column with one numeric sample per row (traces in the
  reference dataset are 2500 samples long, but any consistent length works —
  the model pads to a multiple of `patch_size` automatically).
- Comma-separated and whitespace-separated single-column files are both
  accepted; the delimiter is auto-detected.
- The train/validation/test split is derived deterministically from `--seed`
  (default 42), so training and inference always see the same test set.
