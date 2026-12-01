# Dataset Preparation

Encode raw videos with VVenC, decode with VTM, and merge prediction frames.

## Dataset layout

Extract the MFQEv2 dataset into `data/MFQEv2_dataset/`. Input videos must be YUV420 8-bit, named `<name>_<width>x<height>_<frames>.yuv`.

```text
data/MFQEv2_dataset/
├── train_108/
│   ├── raw/                # Original videos (GT)
│   ├── QP37_lq/            # Decoded videos (LQ)
│   ├── QP37_predicted/     # Merged predictions
│   ├── QP37_bin/           # Encoded bitstreams
│   ├── QP37_log/           # Encoder/decoder logs
│   └── QP37_work/          # Intermediate files per video
└── test_18/                # Same layout as train_108
    └── raw/
```

Only `raw/` is needed initially; output folders are created automatically. The last number in each filename is the frame count, not FPS.

## Run

Run from the MDFI repository root:

```bash
python preapare_dataset/prepare_dataset.py --platform linux --input-dir data/MFQEv2_dataset/train_108/raw --QP 37 --workers 4
python preapare_dataset/prepare_dataset.py --platform linux --input-dir data/MFQEv2_dataset/test_18/raw --QP 37 --workers 4
```

On Windows, use `--platform windows` and your dataset path:

```powershell
python preapare_dataset/prepare_dataset.py --platform windows --input-dir "data\MFQEv2_dataset\train_108\raw" --QP 37 --workers 4
```

Defaults: **50 FPS** (following the MFQEv2 preparation script) and `lowdelay_medium.cfg`. Use `--fps` to change FPS for the whole input folder, `--config` for another VVenC config, or `--output-dir` to save outputs elsewhere.
